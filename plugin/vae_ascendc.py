"""Only the launcher builds the VAE extension. Workers load the published bundle."""
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import torch


def bundle():
    here = Path(__file__).resolve().parent
    root = Path(os.getenv("ASCEND_HOME_PATH") or "/usr/local/Ascend/cann-9.2.1").resolve()
    torch_dir = Path(torch.__file__).parent
    npu_dir = Path(importlib.util.find_spec("torch_npu").origin).parent
    abi = (sysconfig.get_config_var("SOABI"), str(torch_dir), str(npu_dir),
           (torch_dir / "lib/libtorch_cpu.so").stat().st_mtime_ns,
           (npu_dir / "lib/libtorch_npu.so").stat().st_mtime_ns)
    key = hashlib.sha256(repr(abi).encode())
    key.update((root / "aarch64-linux/ascend_toolkit_install.info").read_bytes())
    for name in ("vae_ops.cpp", "vae_w1_swiglu.cpp", "vae_fused_gemm.cpp", "vae_fa261.cpp", "vae_queue.cpp", "vae_build.sh"):
        key.update((here / name).read_bytes())
    cache = Path(os.getenv("H3_ASCENDC_CACHE") or "/tmp/h3_ascendc_cache")
    return cache / ("vae_" + key.hexdigest()), root, torch_dir, npu_dir


def load(build=False):
    if os.getenv("H3_ASCENDC", "1") != "1":
        return None
    try:
        directory = bundle()[0]
        path = directory / "_h3_vae_ext.so"
        if build and not path.is_file():
            cache = directory.parent.resolve()
            cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            with directory.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.is_file():
                    script = Path(__file__).resolve().with_name("vae_build.sh")
                    with tempfile.TemporaryDirectory(dir=cache) as tmp:
                        subprocess.run(["bash", script], cwd=tmp, check=True, timeout=360,
                                       env=dict(os.environ, H3_ASCENDC_CACHE=tmp, TMPDIR=tmp, PYTHON=sys.executable))
                        os.replace(Path(tmp) / directory.name, directory)
        if not path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_h3_vae_ext", path)
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        return lib
    except (ImportError, OSError, AttributeError, subprocess.SubprocessError) as exc:
        if build:
            print(f"[H3] VAE AscendC disabled: {exc}", flush=True)
        return None


def current_ops():
    lib = load()
    if lib is None:
        return None
    import torch_npu
    dev = torch.npu.current_device()
    from ascendc_runtime import clamp_cores
    cores = clamp_cores(int(lib.aiv()), dev, "vector_core_num")
    if cores <= 0:
        return None
    ops = VaeOps(lib, cores)
    aic = lib.aic() if hasattr(lib, "aic") else None
    if isinstance(aic, int):
        ops.cubes = clamp_cores(min(cores // 2, aic), dev, "cube_core_num")
    if ops.cubes <= 0:
        return None
    ops.tuned = ops.cubes in (20, 24)
    return ops


def pack_w1(weight, bias):
    from catlass_fc1 import pack_nz
    # Each 256-column Cube tile holds 128 gate and 128 up channels.
    w = weight.reshape(2, 32, 128, 1024).transpose(0, 1).contiguous().view(8192, 1024)
    b = bias.float().reshape(2, 32, 128).transpose(0, 1).contiguous().view(8192)
    return pack_nz(w), b


def unpack_w1(packed, bias):
    from catlass_fc1 import unpack_nz
    w = unpack_nz(packed).view(32, 2, 128, 1024).transpose(0, 1).contiguous()
    b = bias.view(32, 2, 128).transpose(0, 1).contiguous()
    return w.view(8192, 1024), b.view(8192).bfloat16()


def pack_qkv(weight, bias):
    from catlass_fc1 import pack_nz
    # The source interleaves Q/K/V within each head.
    weight = weight.reshape(16, 3, 64, 1024).transpose(0, 1).contiguous().view(3072, 1024)
    bias = bias.reshape(16, 3, 64).transpose(0, 1).contiguous().view(3072)
    return pack_nz(weight), bias.float().contiguous()


class VaeOps:
    def __init__(self, lib, cores):
        self.lib = lib
        self.cores = cores
        self.cubes = cores // 2
        self._ws = {}
        self.use_w1 = os.getenv("H3_VAE_W1_SWIGLU", "1") == "1"
        # Set H3_VAE_W1_PRELOAD4=0 to restore the two-slot PingpongBias W1 kernel.
        self.preload_w1 = os.getenv("H3_VAE_W1_PRELOAD4", "1") == "1"
        self._logged_w1 = False

        self.use_qkv = os.getenv("H3_VAE_QKV_PACK_FUSED", "1") == "1"
        self._logged_qkv = False
        self.use_fa261 = os.getenv("H3_VAE_FA261", "1") == "1"
        self._logged_fa261 = False
        self.use_out = os.getenv("H3_VAE_OUT_RESSCALE", "1") == "1"
        self.use_w2 = os.getenv("H3_VAE_W2_RESSCALE", "1") == "1"
        self._logged_proj = set()
        self.tuned = self.cubes in (20, 24)

    def _workspace(self, x, dtype):
        # The decoder queues scratch consumers in order on its execution stream.
        key = (x.device, dtype)
        buf = self._ws.get(key)
        if buf is None:
            # Use the largest supported sequence for FA and four full tiles for GEMMs.
            per_core = 3 * (2 * 272 * 272 + 261 * 64) if dtype == torch.float16 else 4 * 128 * 256
            buf = x.new_empty((self.cubes, per_core), dtype=dtype)
            self._ws[key] = buf
        return buf

    def _gemm_workspace(self, x, variant):
        # Each dtype has two M sizes and twelve (direction, swizzle) pairs.
        return self._workspace(x, torch.float32 if 16 <= variant < 40 else torch.bfloat16)

    @property
    def bnsd_out(self):
        return self.tuned and self.use_out

    def proj_scale(self, a, packed, bias, x, scale, variant=None):
        heads = a.ndim == 4
        if variant is None:
            variant = 2 if heads else int(self.tuned and self.cubes == 20 and a.size(-1) == 4096)
        result = torch.empty_like(x)
        scratch = self._gemm_workspace(x, variant)
        self.lib.queued_proj_scale(self.cubes, (a, packed, bias, x, scale, result, scratch), variant)
        width = 1024 if heads else a.size(-1)
        if width not in self._logged_proj:
            name = "OUT" if width == 1024 else "W2"
            print(f"[H3] VAE AscendC {name}+ResScale active (aic={self.cubes})", flush=True)
            self._logged_proj.add(width)
        return result

    def fa261(self, q, k, v):
        seq = q.size(2)
        pad = (seq + 15) // 16 * 16
        size = self.cubes * 3 * (2 * pad * pad + seq * 64)
        scratch = self._workspace(q, torch.float16).view(-1)[:size]
        out = torch.empty_like(q)
        self.lib.queued_fa261(self.cubes, (q, k, v, out, scratch))
        if not self._logged_fa261:
            print(f"[H3] VAE AscendC H3VaeFA261 active (aic={self.cubes})", flush=True)
            self._logged_fa261 = True
        return out

    def rms_only(self, x, weight):
        norm = torch.empty_like(x)
        self.lib.queued_rms_only(self.cores, (x, weight, norm))
        return norm

    def qkv_pack(self, x, packed, bias, cos, sin, variant=None):
        if variant is None:
            variant = 3 if self.tuned else 0
        out = tuple(x.new_empty((x.size(0), 16, x.size(1), 64)) for _ in range(3))
        scratch = self._gemm_workspace(x, variant)
        self.lib.queued_qkv(self.cubes, (x, packed, bias, cos, sin, *out, scratch), variant)
        if not self._logged_qkv:
            print(f"[H3] VAE AscendC QKV+Pack active (aic={self.cubes})", flush=True)
            self._logged_qkv = True
        return out

    def w1_swiglu(self, x, packed, bias, variant=None):
        if variant is None:
            # Variant 40 uses four BF16 slots, M=128, swizzle 1 and direction 0.
            variant = (40 if self.preload_w1 else 4) if self.tuned else 0
        result = x.new_empty((*x.shape[:-1], 4096))
        scratch = self._gemm_workspace(x, variant)
        self.lib.queued_w1(self.cubes, (x, packed, bias, result, scratch), variant)
        if not self._logged_w1:
            print(f"[H3] VAE AscendC W1+SwiGLU active (aic={self.cubes})", flush=True)
            self._logged_w1 = True
        return result

    def pack(self, qkv, cos, sin):
        batch, seq = qkv.shape[:2]
        outputs = tuple(qkv.new_empty((batch, 16, seq, 64)) for _ in range(3))
        self.lib.queued_pack(self.cores, (qkv, cos, sin, *outputs))
        return outputs

    def residual_rms(self, x, delta, scale, weight):
        outputs = (torch.empty_like(x), torch.empty_like(x))
        self.lib.queued_rms(self.cores, (x, delta, scale, weight, *outputs))
        return outputs


if __name__ == "__main__":
    for directory in (*bundle(), sysconfig.get_path("include")):
        print(directory)
