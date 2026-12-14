"""Opt-in BF16 CATLASS FC1. Only the launcher builds the two shared objects."""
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
_seen = set()
FLAG = 'H3_CATLASS_FC1_SWIGLU'


def load(build=False):
    global _lib
    if os.getenv(FLAG, '0') != '1':
        return None
    if _lib is not None:
        return _lib
    try:
        root = Path(__file__).resolve().parent
        cache = Path(os.getenv('H3_ASCENDC_CACHE', tempfile.gettempdir())) / 'm9'
        files = [root / f for f in ('m9_build.sh', 'm9_fc1.cpp', 'm9_queue.cpp')]
        headers = Path(os.getenv('H3_CATLASS_ROOT', str(root / 'third_party' / 'catlass'))) / 'include'
        digest = hashlib.sha256(repr((sys.version, sys.prefix, os.getenv('ASCEND_HOME_PATH'),
                                      str(headers))).encode())
        for path in files + sorted(headers.rglob('*.hpp')):
            digest.update(path.read_bytes())
        bundle = cache / digest.hexdigest()
        so = bundle / '_m9.so'
        if build and not so.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with bundle.with_suffix('.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not so.exists():
                    import torch, torch_npu
                    with tempfile.TemporaryDirectory(dir=cache) as d:
                        stage = Path(d) / 'bundle'
                        stage.mkdir()
                        subprocess.run(['bash', str(files[0]), 'fused'], check=True, cwd=d,
                                       env=dict(os.environ, TMPDIR=str(stage),
                                           H3_PYTHON_INC=sysconfig.get_path('include'),
                                           H3_TORCH_DIR=str(Path(torch.__file__).resolve().parent),
                                           H3_TORCH_NPU_DIR=str(Path(torch_npu.__file__).resolve().parent)),
                                       timeout=120)
                        os.replace(stage, bundle)
        import torch
        spec = importlib.util.spec_from_file_location('_m9', so)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _lib = module
        return module
    except (ImportError, OSError, subprocess.SubprocessError) as error:
        print(f'[H3] CATLASS FC1 disabled: {error}', flush=True)
        os.environ[FLAG] = '0'
        return None


def pack(w):
    n, k = w.shape
    return (w.view(2, n//256, 128, k//16, 16).permute(3, 1, 0, 2, 4)
            .contiguous().view(k//16, n//16, 16, 16))


def unpack(w):
    k1, n1 = w.shape[:2]
    return (w.view(k1, n1//16, 2, 128, 16).permute(2, 1, 3, 0, 4)
            .contiguous().view(n1*16, k1*16))


def install(mlp):
    import torch
    import torch_npu
    if hasattr(mlp, '_h3_fc1'):
        return True
    layer = mlp.fc1
    w = layer.weight
    if (w.device.type != 'npu' or w.dtype != torch.bfloat16 or w.shape != (14336, 5376)
            or layer.bias is not None or getattr(layer, 'gather_output', False)):
        return False
    lib = load()
    if lib is None:
        return False
    cores = lib.cores()
    if cores <= 0:
        return False
    raw = torch_npu.npu_format_cast(w.data, 2) if torch_npu.get_npu_format(w) == 29 else w.data
    w.data = pack(raw)

    def project(x):
        padded = getattr(x, '_h3_fc1_padded', None)
        z = x if padded is None else padded
        if padded is not None:
            del x._h3_fc1_padded
        if (z.ndim != 2 or z.shape[1] != 5376 or z.dtype != w.dtype or z.device != w.device
                or not z.is_contiguous() or not 0 < len(z) <= 98304 or len(z) % 128):
            if 'fallback' not in _seen:
                print(f'[H3] CATLASS FC1 fallback shape={tuple(z.shape)} contig={z.is_contiguous()}', flush=True)
                _seen.add('fallback')
            return mlp.act_fn(torch.mm(x, unpack(w).t()))
        key = (len(x), len(z))
        if key not in _seen:
            print(f'[H3] CATLASS FC1+SwiGLU active rows={len(x)} padded={len(z)} cores={cores}', flush=True)
            _seen.add(key)
        y = z.new_empty((len(z), 7168))
        ws = z.new_empty((cores, 2, 128, 256))
        lib.launch((z, w, y, ws), len(z), 1)
        return y if padded is None else y[:len(x)]

    def forward(x):
        return mlp.fc2(project(x))[0]

    mlp._h3_fc1 = project
    mlp.forward = forward
    return True




def pack_nz(w):
    n, k = w.shape
    return w.view(n // 16, 16, k // 16, 16).permute(2, 0, 1, 3).contiguous()


def unpack_nz(w):
    k1, n1 = w.shape[:2]
    return w.permute(1, 2, 0, 3).contiguous().view(n1 * 16, k1 * 16)


def install_mm(layer):
    import torch
    import torch_npu
    if getattr(layer, '_h3_m25_nz', False):
        return True
    w = layer.weight
    if (w.device.type != 'npu' or w.dtype != torch.bfloat16 or w.ndim != 2
            or getattr(w, 'shape', None) not in ((5376, 3584), (5376, 7168))
            or getattr(layer, 'bias', None) is not None or getattr(layer, 'gather_output', False)):
        return False
    lib = load()
    if lib is None or not hasattr(lib, 'launch_mm'):
        return False
    cores = lib.cores()
    if cores <= 0:
        return False
    n, k = w.shape
    raw = torch_npu.npu_format_cast(w.data, 2) if torch_npu.get_npu_format(w) == 29 else w.data
    w.data = pack_nz(raw)
    layer._h3_m25_nz = True
    layer._h3_m25_shape = (n, k)

    def mm_into(x_sl, out_sl):
        lib.launch_mm((x_sl, w, out_sl), len(x_sl), k)

    layer._h3_m25_mm = mm_into
    layer._h3_m25_unpack = lambda: unpack_nz(w)
    if ('m25', k) not in _seen:
        print(f'[H3] CATLASS AIC-only GEMM active shape=({n}, {k}) cores={cores}', flush=True)
        _seen.add(('m25', k))
    return True


if __name__ == "__main__":
    assert load(build=True) is not None
