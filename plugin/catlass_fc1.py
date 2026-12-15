"""Opt-in BF16 CATLASS FC1 (standard & Strassen-Winograd). Only the launcher builds the shared objects."""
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
_strassen_ws = {}
FLAG = 'H3_CATLASS_FC1_SWIGLU'
STRASSEN_FLAG = 'H3_STRASSEN_FC1'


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
                                       timeout=360)
                        os.replace(stage, bundle)
        import torch
        spec = importlib.util.spec_from_file_location('_m9', so)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Direct tail callers may request more than the current device quota.
        tail = module.fc1_tail

        def fc1_tail(tensors, rows, cores=0):
            from ascendc_runtime import clamp_cores
            if cores > 0:
                cores = clamp_cores(cores, tensors[0].device, 'cube_core_num')
            return tail(tensors, rows, cores)

        module.fc1_tail = fc1_tail

        # Legacy direct callers can still supply two slots. Keep any replacement
        # alive on the original tile across asynchronous queue submissions.
        launch = module.strassen_fc1

        def strassen_fc1(tensors, *args):
            tile = tensors[5]
            cores = args[7] if len(args) > 7 and args[7] > 0 else module.cores()
            if tile.numel() < cores * 4 * 128 * 256:
                scratch = getattr(tile, '_h3_qkv_tile4', None)
                if scratch is None or scratch.size(0) < cores:
                    scratch = tile.new_empty((cores, 4, 128, 256))
                    tile._h3_qkv_tile4 = scratch
                tensors = (*tensors[:5], scratch, tensors[6])
            return launch(tensors, *args)

        module.strassen_fc1 = strassen_fc1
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


def pack_nz(w):
    n, k = w.shape
    return w.view(n // 16, 16, k // 16, 16).permute(2, 0, 1, 3).contiguous()


def unpack_nz(w):
    k1, n1 = w.shape[:2]
    return w.permute(1, 2, 0, 3).contiguous().view(n1 * 16, k1 * 16)


def pack_strassen(w):
    """Exact lossless 4-quadrant nZ permutation of (14336, 5376): [b0, b1, b2, b3]."""
    import torch
    hn, hk = 7168, 2688
    return torch.stack((
        pack_nz(w[:hn, :hk]),
        pack_nz(w[hn:, :hk]),
        pack_nz(w[:hn, hk:]),
        pack_nz(w[hn:, hk:]),
    ), dim=0).contiguous()


def unpack_strassen(wq):
    """Exact inverse of pack_strassen -> (14336, 5376)."""
    import torch
    b0, b1, b2, b3 = (unpack_nz(wq[i]) for i in range(4))
    return torch.cat((torch.cat((b0, b2), dim=1), torch.cat((b1, b3), dim=1)), dim=0).contiguous()


def _get_strassen_ws(device, dtype, cores, need_hm):
    import torch
    ws = _strassen_ws.get(device)
    if ws is None:
        cap_hm = max(25344, ((need_hm + 127) // 128) * 128)
        ws = dict(
            ws_b=torch.empty((4, 168, 448, 16, 16), dtype=dtype, device=device),
            ws_a=torch.empty((4, cap_hm, 2688), dtype=dtype, device=device),
            ws_tile=torch.empty((cores, 4, 128, 256), dtype=dtype, device=device),
            c_save=torch.empty((cores, 2, 64, 256), dtype=dtype, device=device),
            cap_hm=cap_hm,
        )
        _strassen_ws[device] = ws
    elif need_hm > ws['cap_hm']:
        cap_hm = ((need_hm + 127) // 128) * 128
        ws['ws_a'] = torch.empty((4, cap_hm, 2688), dtype=dtype, device=device)
        ws['cap_hm'] = cap_hm
    return ws


def _resolve_spans(rows, bounded=False):
    """Return list of (start, end, hm, dst_off) per image with strict within-image isolation."""
    try:
        from image_wave import _layout
        raw = (_layout.get() or {}).get(rows)
        if raw is not None and not 1 <= len(raw) <= 3:
            return None
    except Exception:
        raw = None
    if raw and 1 <= len(raw) <= 3:
        out = []
        dst = pos = 0
        for s, e, *_ in raw:
            ln = e - s
            if s != pos or e > rows or ln < 256:
                return None
            hm = (ln + 31) // 32 * 16 if bounded else ln // 256 * 128
            out.append((int(s), int(e), int(hm), int(dst)))
            dst += hm
            pos = e
        return out if pos == rows else None
    if rows >= 16384:
        hm = (rows + 31) // 32 * 16 if bounded else rows // 256 * 128
        return [(0, rows, hm, 0)]
    return None


def _check_fc2_apre(ws_a_fc2, spans, inputs):
    """The FC2 transform is compact, with no padding or FC1 tail rows."""
    import torch
    if not spans:
        raise ValueError('FC2 apre requires Strassen spans')
    expected = (4, sum(sp[2] for sp in spans), 3584)
    if (ws_a_fc2.shape != expected or ws_a_fc2.dtype != torch.bfloat16
            or ws_a_fc2.device != inputs[0].device or not ws_a_fc2.is_contiguous()):
        raise ValueError(f'expected contiguous BF16 FC2 apre workspace {expected} on {inputs[0].device}')
    begin = ws_a_fc2.data_ptr()
    end = begin + ws_a_fc2.numel() * ws_a_fc2.element_size()
    if any(t.data_ptr() < end and begin < t.data_ptr() + t.numel() * t.element_size() for t in inputs):
        raise ValueError('FC2 apre workspace overlaps FC1 tensors')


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
    from ascendc_runtime import clamp_cores
    hardware_cores = lib.cores()
    cores = clamp_cores(hardware_cores, w.device, 'cube_core_num')
    if cores <= 0:
        return False
    # Older queue modules only accept complete 128-row half tiles.
    bounded = getattr(lib, 'STRASSEN_HALF_ALIGN', None) == 16
    raw = torch_npu.npu_format_cast(w.data, 2) if torch_npu.get_npu_format(w) == 29 else w.data

    use_strassen = os.getenv(STRASSEN_FLAG, '1') == '1' and hasattr(lib, 'strassen_fc1')
    if use_strassen:
        w.data = pack_strassen(raw)
        hardware_aiv = lib.aiv() if hasattr(lib, 'aiv') else hardware_cores * 2
        full_aiv = clamp_cores(hardware_aiv, w.device, 'vector_core_num')

        def strassen_prep(phase, *pargs):
            if phase == 'init':
                y, av_cores = pargs
                spans = _resolve_spans(len(y), bounded)
                if not spans or not y.is_contiguous() or y.dtype != w.dtype or y.device != w.device:
                    return None
                total_hm = sum(sp[2] for sp in spans)
                ws = _get_strassen_ws(w.device, w.dtype, hardware_cores, total_hm)
                lib.strassen_bpre((w, ws['ws_b']), min(av_cores, full_aiv))
                return dict(
                    y_ptr=y.data_ptr(),
                    y_len=len(y),
                    spans=spans,
                    r_done=[0] * len(spans), launched=[False] * len(spans),
                    ws=ws,
                    total_hm=total_hm,
                )
            elif phase == 'chunk':
                state, y, sl_stop, av_cores = pargs
                if state is None:
                    return
                ws = state['ws']
                for i, (s, e, hm, dst) in enumerate(state['spans']):
                    done = state['r_done'][i]
                    ready = hm if sl_stop >= e else min(hm, max(0, sl_stop - s - hm))
                    if ready > done:
                        lib.strassen_apre((y, ws['ws_a']), ws['cap_hm'], s, dst, hm,
                                          min(av_cores, full_aiv), done, ready - done, *((e - s,) if bounded else ()))
                        state['r_done'][i] = ready
                        state['launched'][i] = ready == hm

        def project_strassen(x, ws_a_fc2=None):
            padded = getattr(x, '_h3_fc1_padded', None)
            if padded is not None:
                del x._h3_fc1_padded
            state = getattr(x, '_h3_strassen_state', None)
            if state is not None:
                del x._h3_strassen_state
            if (x.ndim != 2 or x.shape[1] != 5376 or x.dtype != w.dtype or x.device != w.device
                    or not x.is_contiguous() or len(x) <= 0 or len(x) > 98304):
                if ws_a_fc2 is not None:
                    raise ValueError('FC2 apre requires a valid BF16 FC1 input')
                return mlp.act_fn(torch.mm(x, unpack_strassen(w).t()))
            if len(x) < 16384:
                if ws_a_fc2 is not None:
                    raise ValueError('FC2 apre requires Strassen spans')
                ws = _get_strassen_ws(w.device, w.dtype, hardware_cores, 128)
                y = x.new_empty((len(x), 7168))
                lib.fc1_tail((x, w, y, ws['ws_tile']), len(x), cores)
                return y
            spans = None
            if (state is not None and state['y_ptr'] == x.data_ptr()
                    and state['y_len'] == len(x) and all(state['launched'])):
                spans = state['spans']
                ws = state['ws']
            else:
                spans = _resolve_spans(len(x), bounded)
                if not spans:
                    if ws_a_fc2 is not None:
                        raise ValueError('FC2 apre requires Strassen spans')
                    ws = _get_strassen_ws(w.device, w.dtype, hardware_cores, 128)
                    y = x.new_empty((len(x), 7168))
                    lib.fc1_tail((x, w, y, ws['ws_tile']), len(x), cores)
                    return y
                total_hm = sum(sp[2] for sp in spans)
                ws = _get_strassen_ws(w.device, w.dtype, hardware_cores, total_hm)
                lib.strassen_bpre((w, ws['ws_b']), full_aiv)
                for s, e, hm, dst in spans:
                    lib.strassen_apre((x, ws['ws_a']), ws['cap_hm'], s, dst, hm, full_aiv, 0, hm,
                                      *((e - s,) if bounded else ()))
            key = ('strassen', len(x), len(spans), state is not None)
            if key not in _seen:
                print(f'[H3] Strassen-Winograd FC1+SwiGLU active rows={len(x)} imgs={len(spans)} '
                      f'overlap={state is not None} cores={cores}', flush=True)
                _seen.add(key)
            y = x.new_empty((len(x), 7168))
            sp_args = [0, 0, 0, 0, 0, 0]
            lengths = [0, 0, 0] if bounded else []
            for idx, (s, e, hm, dst) in enumerate(spans):
                sp_args[2 * idx] = s
                sp_args[2 * idx + 1] = hm
                if bounded:
                    lengths[idx] = e - s
            tensors = (x, ws['ws_a'], w, ws['ws_b'], y, ws['ws_tile'], ws['c_save'])
            if ws_a_fc2 is None:
                lib.strassen_fc1(tensors, ws['cap_hm'], *sp_args, cores, *lengths)
            else:
                _check_fc2_apre(ws_a_fc2, spans, tensors)
                lib.strassen_fc1_apre(tensors + (ws_a_fc2,), ws['cap_hm'], *sp_args, cores, *lengths)
            if not bounded:
                for s, e, hm, _ in spans:
                    start = s + 2 * hm
                    if start < e:
                        lib.fc1_tail((x[start:e], w, y[start:e], ws['ws_tile']), e - start, cores)
            return y

        def forward(x):
            return mlp.fc2(project_strassen(x))[0]

        mlp._h3_fc1 = project_strassen
        mlp._h3_strassen_prep = strassen_prep
        mlp.forward = forward
        return True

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
        ws = z.new_empty((hardware_cores, 2, 128, 256))
        lib.launch((z, w, y, ws), len(z), 1)
        return y if padded is None else y[:len(x)]

    def forward(x):
        return mlp.fc2(project(x))[0]

    mlp._h3_fc1 = project
    mlp.forward = forward
    return True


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
    # Resolve the device limit once for this layer, outside the chunk loop.
    from ascendc_runtime import clamp_cores
    cores = clamp_cores(lib.cores(), w.device, 'cube_core_num')
    if cores <= 0:
        return False
    n, k = w.shape
    raw = torch_npu.npu_format_cast(w.data, 2) if torch_npu.get_npu_format(w) == 29 else w.data
    w.data = pack_nz(raw)
    layer._h3_m25_nz = True
    layer._h3_m25_shape = (n, k)

    # Only the order of independent output tiles changes between chunks.
    flip = 0

    def mm_into(x_sl, out_sl):
        nonlocal flip
        rows = len(x_sl)
        if rows < 1024:
            flip = 0
        lib.launch_mm((x_sl, w, out_sl), rows, k, cores, flip)
        if rows >= 1024:
            flip ^= 1

    layer._h3_m25_mm = mm_into
    layer._h3_m25_unpack = lambda: unpack_nz(w)
    if ('m25', k) not in _seen:
        print(f'[H3] CATLASS AIC-only GEMM active shape=({n}, {k}) cores={cores}', flush=True)
        _seen.add(('m25', k))
    return True


if __name__ == "__main__":
    assert load(build=True) is not None
