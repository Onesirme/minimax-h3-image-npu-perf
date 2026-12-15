"""Optional AscendC launchers. Only the launcher builds the shared object."""
from functools import wraps
import importlib.util
import sysconfig
from ctypes import c_float
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

_lib = None
_error = None
_active = set()


def load(build=False):
    global _lib, _error
    if os.getenv("H3_ASCENDC", "1") != "1":
        return None
    if _lib is not None:
        return _lib
    try:
        root = Path(os.getenv("ASCEND_HOME_PATH") or "/usr/local/Ascend/cann-9.2.1").resolve()
        compiler = root / "aarch64-linux/bin/bisheng"
        if not os.access(compiler, os.X_OK):
            compiler = shutil.which("bisheng") or compiler
        if not os.access(compiler, os.X_OK):
            raise FileNotFoundError(compiler)
        src = Path(__file__).with_name("ascendc_ops.cpp")
        version = (root / "aarch64-linux/ascend_toolkit_install.info").read_bytes()
        bridge = src.with_name("ascendc_queue.cpp")
        torch = Path(importlib.util.find_spec("torch").origin).parent
        npu = Path(importlib.util.find_spec("torch_npu").origin).parent
        abi = (sysconfig.get_config_var("SOABI"), str(torch), str(npu),
               (torch / "lib/libtorch_cpu.so").stat().st_mtime_ns,
               (npu / "lib/libtorch_npu.so").stat().st_mtime_ns)
        key = hashlib.sha256(src.read_bytes() + bridge.read_bytes() + version + repr(abi).encode()).hexdigest()
        cache = Path(os.getenv("H3_ASCENDC_CACHE") or "/tmp/h3_ascendc_cache")
        bundle = cache / key
        so = bundle / "_h3_ascendc_ext.so"
        if build and not so.exists():
            cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            lock_deadline = time.monotonic() + 360
            with bundle.with_suffix(".lock").open("a") as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= lock_deadline:
                            raise TimeoutError
                        time.sleep(.05)
                if not so.exists():
                    with tempfile.TemporaryDirectory(dir=cache) as d:
                        staging = Path(d) / "bundle"
                        staging.mkdir()
                        deadline = time.monotonic() + 360
                        tmp = staging / "ops.so"
                        subprocess.run([compiler, "-x", "asc", "--npu-arch=dav-2201",
                                        "-O3", "-std=c++17", "-fPIC", "-shared", src,
                                        "-I" + str(root / "include"), "-L" + str(root / "lib64"),
                                        "-lascendcl", "-lruntime", "-lascendc_runtime", "-o", tmp],
                                       cwd=d, capture_output=True, check=True,
                                       timeout=deadline - time.monotonic())
                        started = time.monotonic()
                        includes = (sysconfig.get_path("include"), root / "include",
                                    torch / "include", torch / "include/torch/csrc/api/include",
                                    npu / "include", npu / "include/third_party/acl/inc")
                        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                                        *("-I" + str(i) for i in includes), bridge, "-L" + str(staging),
                                        "-L" + str(npu / "lib"), "-L" + str(torch / "lib"),
                                        "-L" + str(root / "lib64"), "-l:ops.so", "-ltorch_npu",
                                        "-ltorch_python", "-ltorch_cpu", "-lc10", "-lascendcl",
                                        f"-Wl,-rpath,$ORIGIN:{npu}/lib:{torch}/lib:{root}/lib64",
                                        "-o", staging / so.name], cwd=d, capture_output=True,
                                       check=True, timeout=deadline - time.monotonic())
                        print("queue_compile_sec", time.monotonic() - started, flush=True)
                        os.replace(staging, bundle)
        importlib.import_module("torch")  # Initialize libtorch and the Python tensor type first.
        spec = importlib.util.spec_from_file_location("_h3_ascendc_ext", so)
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        for name in ("gate", "gate_p2p", "pack", "unpack"):
            getattr(lib, "queued_" + name)
        _lib = lib
        return lib
    except Exception as exc:
        _error = exc
        os.environ["H3_ASCENDC"] = "0"
        return None


_limit_cache = {}
_limit_getter = None


def _device_limit(npu, dev, key):
    global _limit_getter
    query = npu.get_device_limit
    setter = getattr(npu, "set_device_limit", None)
    if setter is None:
        # Without a setter hook we cannot safely cache a mutable quota.
        return int(query(dev)[key])
    if query is not _limit_getter:
        _limit_cache.clear()
        _limit_getter = query
    if getattr(setter, "_h3_limit_hook", False) is not True:
        @wraps(setter)
        def set_device_limit(*args, **kwargs):
            try:
                return setter(*args, **kwargs)
            finally:
                _limit_cache.clear()

        set_device_limit._h3_limit_hook = True
        npu.set_device_limit = set_device_limit

    if (dev, key) not in _limit_cache:
        limits = query(dev)
        for name in ("cube_core_num", "vector_core_num"):
            _limit_cache[dev, name] = int(limits.get(name, 0))
    return _limit_cache[dev, key]


def clamp_cores(count, dev, key):
    """Limit the hardware count to the current device quota when available."""
    import torch
    try:
        if not isinstance(dev, int):
            dev = getattr(dev, "index", None)
        if dev is None:
            dev = torch.npu.current_device()
        limit = _device_limit(torch.npu, dev, key)
    except Exception:
        return count
    return min(count, limit) if limit > 0 else count


def aiv_count(dev=None):
    lib = load()
    return 0 if lib is None else clamp_cores(int(lib.aiv()), dev, "vector_core_num")


def run(name, tensors, *params, cores=None):
    if os.getenv("H3_ASCENDC_" + name.upper(), "1" if name in ("pack", "gate_p2p") else "0") != "1":
        return False
    lib = load()
    if lib is None:
        return False
    import torch
    strided = (1, 4, 5) if name == "gate" else ((1, 5, 6) if name == "gate_p2p" else ())
    if any(t.device != tensors[0].device or t.device.type != "npu" or
           (j not in strided and not t.is_contiguous()) for j, t in enumerate(tensors)):
        return False
    if any(t.dtype != torch.bfloat16 for t in (
            tensors[:6] + tensors[7:] if name == "gate" else
            tensors[:7] + tensors[8:] if name == "gate_p2p" else
            tensors[:-1] if name == "pack" else tensors)):
        return False
    if name in ("gate", "gate_p2p"):
        idx_pos = 6 if name == "gate" else 7
        if tensors[idx_pos].dtype not in (torch.int32, torch.int64):
            return False
        if any(tensors[j].stride(1) != 1 or tensors[j].stride(0) % 16 for j in strided):
            return False
        params += tuple(tensors[j].stride(0) for j in strided)
    if name == "pack" and tensors[-1].dtype != torch.float16:
        return False
    full_cores = clamp_cores(lib.aiv(), tensors[0].device, "vector_core_num")
    if full_cores <= 0:
        return False
    cores = full_cores if cores is None else max(1, min(int(cores), full_cores))
    scalars = tuple(v.value if isinstance(v, c_float) else v for v in params)
    getattr(lib, "queued_" + name)(cores, tensors, *scalars)
    if name not in _active:
        _active.add(name)
        if name == "gate":
            print(f"[H3] ascendc gate_norm active (aiv={cores}, rows={params[0]}, "
                  f"idx_dtype={tensors[6].dtype})", flush=True)
        elif name == "gate_p2p":
            print(f"[H3] ascendc gate_p2p active (aiv={cores}, rows={params[0]}, "
                  f"idx_dtype={tensors[7].dtype})", flush=True)
        elif name == "unpack":
            print(f"[H3] ascendc unpack active (aiv={cores}, total={params[0]}, pad={params[1]})", flush=True)
        else:
            print(f"[H3] ascendc qkv_pack active (aiv={cores}, total={params[2]}, "
                  f"used={params[3]}, pad={params[4]})", flush=True)
    return True


if __name__ == "__main__":
    start = time.monotonic()
    if load(True) is None:
        print(getattr(_error, "stderr", b"").decode(), flush=True)
        raise _error
    elapsed = time.monotonic() - start
    print("compile_sec", elapsed)
    Path(os.environ["TMPDIR"], "compile_sec").write_text(str(elapsed))
    os.environ["H3_ASCENDC"] = "0"
    assert load() is None
    print("fallback PASS")
