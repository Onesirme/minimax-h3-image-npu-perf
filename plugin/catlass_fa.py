"""Opt-in M14c 3-Q L1-reuse Head-Major FlashAttention (BNSD -> direct BSND)."""
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

_lib = None
_ws = {}
_seen = set()
FLAG = "H3_M12_FA"


def load(build=False):
    global _lib
    if os.getenv(FLAG, "0") != "1":
        return None
    if _lib is not None:
        return _lib
    try:
        root = Path(__file__).resolve().parent
        cache = Path(os.getenv("H3_ASCENDC_CACHE", tempfile.gettempdir())) / "m12"
        files = [root / f for f in ("m12_build.sh", "m12_fa.cpp", "m12_queue.cpp", "qk_matmul_m12.hpp", "pv_matmul_m12c.hpp")]
        headers = Path(os.getenv("H3_CATLASS_ROOT", str(root / "third_party" / "catlass"))) / "include"
        fa3 = Path(os.getenv("H3_FA3_ROOT", str(root / "third_party" / "fa3")))
        digest = hashlib.sha256(repr((sys.version, sys.prefix, os.getenv("ASCEND_HOME_PATH"), str(headers), str(fa3))).encode())
        for path in files:
            digest.update(path.read_bytes())
        bundle = cache / digest.hexdigest()
        so = bundle / "_m12.so"
        if build and not so.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with bundle.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not so.exists():
                    import torch, torch_npu
                    with tempfile.TemporaryDirectory(dir=cache) as d:
                        stage = Path(d) / "bundle"
                        stage.mkdir()
                        subprocess.run(
                            ["bash", str(files[0])],
                            check=True,
                            cwd=d,
                            env=dict(
                                os.environ,
                                TMPDIR=str(stage),
                                H3_PYTHON_INC=sysconfig.get_path("include"),
                                H3_TORCH_DIR=str(Path(torch.__file__).resolve().parent),
                                H3_TORCH_NPU_DIR=str(Path(torch_npu.__file__).resolve().parent),
                            ),
                            timeout=360,
                        )
                        os.replace(stage, bundle)
        import torch
        spec = importlib.util.spec_from_file_location("_m12", so)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _lib = module
        return module
    except (ImportError, OSError, subprocess.SubprocessError) as error:
        print(f"[H3] M12 FA disabled: {error}", flush=True)
        os.environ[FLAG] = "0"
        return None


def _core_counts(lib, dev):
    from ascendc_runtime import clamp_cores
    # Keep workspace capacity at the hardware bound and limit only the launch grid.
    hardware = lib.cores()
    return hardware, clamp_cores(hardware, dev, "cube_core_num")


def run_bsnd(q, k, v_fp16, out_bsnd, used):
    """Run dense BNSD -> direct BSND into out_bsnd[:used] (shape [used, 28, 128])."""
    import torch
    lib = load()
    if lib is None:
        return False
    stride_s = q.shape[2]
    heads = q.shape[1]
    dev = q.device
    hardware, cores = _core_counts(lib, dev)
    if cores <= 0:
        return False
    ws = _ws.get(dev)
    mode = int(os.getenv("H3_M12_MODE", "35124"))
    if mode == 35124 and heads * ((used + 383) // 384) // cores + 3 > 256:
        return False
    q_blocks, slots = (3, 4) if mode in (35123, 35124) else (2, 3)
    need = hardware * slots * q_blocks * 128 * (4 * 512 + 4 * 128)
    if ws is None or ws.numel() < need:
        ws = torch.empty((need,), dtype=torch.uint8, device=dev)
        _ws[dev] = ws
    lib.launch((q, k, v_fp16, out_bsnd, ws), int(used), int(stride_s), int(heads), mode, cores)
    if (used, stride_s, mode) not in _seen:
        print(f"[H3] M12 FA active used={used} stride={stride_s} heads={heads} cores={cores} mode={mode}", flush=True)
        _seen.add((used, stride_s, mode))
    return True


def run_bsnd_batch(groups, out_bsnd, requests):
    """Write independent BNSD documents into successive BSND spans, including padding."""
    import torch
    if not groups or len(groups) != len(requests):
        return False
    lib = load()
    if lib is None:
        return False
    dev = out_bsnd.device
    heads = groups[0][0].shape[1]
    if (out_bsnd.shape != (sum(r[0] for r in requests), heads, 128)
            or out_bsnd.dtype != torch.bfloat16 or not out_bsnd.is_contiguous()):
        return False
    docs = []
    offset = groups_3q = 0
    for (q, k, v), (total, used, stride) in zip(groups, requests, strict=True):
        if (not 0 < used <= total or used > stride or q.shape != (1, heads, stride, 128)
                or k.shape != q.shape or v.shape != q.shape or q.dtype != torch.bfloat16
                or k.dtype != q.dtype or v.dtype != torch.float16
                or any(t.device != dev or not t.is_contiguous() for t in (q, k, v))):
            return False
        docs.append((q, k, v, out_bsnd[offset:offset + total], used, stride, total))
        groups_3q += heads * ((used + 383) // 384)
        offset += total
    hardware, cores = _core_counts(lib, dev)
    if cores <= 0:
        return False
    if (len(docs) == 1 or len(docs) > 4 or os.getenv("H3_M12_MODE", "35124") != "35124"
            or any(not 512 < r[1] <= 32768 for r in requests)
            or heads > 64 or groups_3q // cores + 3 > 512):
        for q, k, v, y, used, _, total in docs:
            if not run_bsnd(q, k, v, y[:used], used):
                return False
            if used < total:
                y[used:].zero_()
        return True
    ws = _ws.get(dev)
    need = hardware * 4 * 3 * 128 * (4 * 512 + 4 * 128)
    if ws is None or ws.numel() < need:
        ws = torch.empty((need,), dtype=torch.uint8, device=dev)
        _ws[dev] = ws
    lib.launch_batch(tuple(docs), ws, heads, cores)
    if "batch" not in _seen:
        print(f"[H3] M12 FA batch active docs={len(docs)} heads={heads} cores={cores}", flush=True)
        _seen.add("batch")
    return True
