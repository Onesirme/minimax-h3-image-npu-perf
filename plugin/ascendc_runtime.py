"""Optional AscendC launchers. Only the launcher builds the shared object."""
import ctypes as C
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
        compiler = shutil.which("bisheng") or root / "aarch64-linux/bin/bisheng"
        if not os.access(compiler, os.X_OK):
            raise FileNotFoundError(compiler)
        src = Path(__file__).with_name("ascendc_ops.cpp")
        version = (root / "aarch64-linux/ascend_toolkit_install.info").read_bytes()
        key = hashlib.sha256(src.read_bytes() + version).hexdigest()
        cache = Path(os.getenv("H3_ASCENDC_CACHE") or "/tmp/h3_ascendc_cache")
        so = cache / (key + ".so")
        if build and not so.exists():
            cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            deadline = time.monotonic() + 45
            with so.with_suffix(".lock").open("a") as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError
                        time.sleep(.05)
                if not so.exists():
                    with tempfile.TemporaryDirectory(dir=cache) as d:
                        tmp = Path(d) / "ops.so"
                        subprocess.run([compiler, "-x", "asc", "--npu-arch=dav-2201",
                                        "-O3", "-std=c++17", "-fPIC", "-shared", src,
                                        "-I" + str(root / "include"), "-L" + str(root / "lib64"),
                                        "-lascendcl", "-lruntime", "-lascendc_runtime", "-o", tmp],
                                       cwd=d, capture_output=True, check=True,
                                       timeout=deadline - time.monotonic())
                        os.replace(tmp, so)
        lib = C.CDLL(str(so))
        for name in ("gate", "pack", "unpack"):
            getattr(lib, name).restype = None
        _lib = lib
        return lib
    except Exception as exc:
        _error = exc
        os.environ["H3_ASCENDC"] = "0"
        return None


def run(name, tensors, *params):
    if os.getenv("H3_ASCENDC_" + name.upper(), "1" if name == "pack" else "0") != "1":
        return False
    lib = load()
    if lib is None:
        return False
    import torch
    strided = (1, 4, 5) if name == "gate" else ()
    if any(t.device != tensors[0].device or t.device.type != "npu" or
           (j not in strided and not t.is_contiguous()) for j, t in enumerate(tensors)):
        return False
    if any(t.dtype != torch.bfloat16 for t in (
            tensors[:6] + tensors[7:] if name == "gate" else
            tensors[:-1] if name == "pack" else tensors)):
        return False
    if name == "gate":
        if tensors[6].dtype not in (torch.int32, torch.int64):
            return False
        if any(tensors[j].stride(1) != 1 or tensors[j].stride(0) % 16 for j in strided):
            return False
        params += tuple(tensors[j].stride(0) for j in strided)
    if name == "pack" and tensors[-1].dtype != torch.float16:
        return False
    stream = torch.npu.current_stream(tensors[0].device)
    cores = lib.aiv()
    if cores <= 0:
        return False
    getattr(lib, name)(cores, C.c_void_p(stream.npu_stream),
                       *(C.c_void_p(t.data_ptr()) for t in tensors), *params)
    if name not in _active:
        _active.add(name)
        if name == "gate":
            print(f"[H3] ascendc gate_norm active (aiv={cores}, rows={params[0]}, "
                  f"idx_dtype={tensors[6].dtype})", flush=True)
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
