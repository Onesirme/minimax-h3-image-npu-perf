"""Opt-in BF16 CATLASS QKV. Only the launcher builds the two shared objects."""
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
FLAG = 'H3_CATLASS_QKV_PACK'


def _preload_pack(module):
    pack = module.pack

    def checked_pack(tensors, meta, eps, fp16, cap, cores, nb, sw, mode):
        if mode == 1:
            # FC1 and the tail kernels still own two slots. Keep the four
            # Strassen slots alive with that workspace across queued launches.
            tile = tensors[8]
            count = cores or module.cores()
            if tile.numel() < count * 4 * 128 * 256:
                scratch = getattr(tile, '_h3_qkv_tile4', None)
                if scratch is None or scratch.size(0) < count:
                    scratch = tile.new_empty((count, 4, 128, 256))
                    tile._h3_qkv_tile4 = scratch
                tensors = (*tensors[:8], scratch, *tensors[9:])
        return pack(tensors, meta, eps, fp16, cap, cores, nb, sw, mode)

    return checked_pack


def load(build=False):
    global _lib
    if os.getenv(FLAG, '0') != '1':
        return None
    if _lib is not None:
        return _lib
    try:
        root = Path(__file__).resolve().parent
        cache = Path(os.getenv('H3_ASCENDC_CACHE', tempfile.gettempdir())) / 'r24'
        files = [root / f for f in ('r24_build.sh', 'r24_qkv.cpp', 'r24_queue.cpp')]
        headers = Path(os.getenv('H3_CATLASS_ROOT', str(root / 'third_party' / 'catlass'))) / 'include'
        digest = hashlib.sha256(repr((sys.version, sys.prefix, os.getenv('ASCEND_HOME_PATH'),
                                      str(headers))).encode())
        for path in files + sorted(headers.rglob('*.hpp')):
            digest.update(path.read_bytes())
        bundle = cache / digest.hexdigest()
        so = bundle / '_r24.so'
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
        spec = importlib.util.spec_from_file_location('_r24', so)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.pack = _preload_pack(module)
        _lib = module
        return module
    except (ImportError, OSError, subprocess.SubprocessError) as error:
        print(f'[H3] CATLASS QKV disabled: {error}', flush=True)
        os.environ[FLAG] = '0'
        return None


def pack(w):
    """Row-major [N,K] to CATLASS nZ [K/16,N/16,16,16]."""
    n, k = w.shape
    return w.view(n, k//16, 16).permute(1, 0, 2).contiguous().view(k//16, n//16, 16, 16)


def unpack(w):
    k1, n1 = w.shape[:2]
    return w.view(k1, n1*16, 16).transpose(0, 1).contiguous().view(n1*16, k1*16)


STRASSEN_FLAG = 'H3_STRASSEN_QKV'
_strassen_ws = {}


def pack_strassen(w):
    """Split each Q/K/V group at head 14, then pack K-major quadrants in nZ."""
    import torch
    if w.shape != (10752, 5376):
        raise ValueError('expected QKV weight [10752,5376]')
    halves = w.reshape(3, 2, 1792, 5376).transpose(0, 1).contiguous().view(2, 5376, 5376)
    return torch.stack([pack(half[:, k:k+2688]) for k in (0, 2688) for half in halves])


def unpack_strassen(w):
    import torch
    if w.shape != (4, 168, 336, 16, 16):
        raise ValueError('expected four nZ QKV quadrants')
    halves = torch.stack([torch.cat((unpack(w[i]), unpack(w[i+2])), 1) for i in range(2)])
    return halves.view(2, 3, 1792, 5376).transpose(0, 1).contiguous().view(10752, 5376)


def _get_strassen_ws(device, dtype, cores, need_hm):
    import torch
    # R42 owns the larger B buffer. QKV uses its contiguous prefix between FC1 calls.
    fc1 = sys.modules.get('catlass_fc1') or sys.modules.get('plugin.catlass_fc1')
    shared = getattr(fc1, '_strassen_ws', None)
    if shared is not None:
        ws = shared.get(device)
        if ws is not None and ws['cap_hm'] >= need_hm:
            return ws
        return fc1._get_strassen_ws(device, dtype, cores, need_hm)
    ws = _strassen_ws.get(device)
    if ws is None:
        ws = dict(ws_b=torch.empty((4, 168, 336, 16, 16), dtype=dtype, device=device),
                  ws_tile=torch.empty((cores, 2, 128, 256), dtype=dtype, device=device),
                  cap_hm=0)
        _strassen_ws[device] = ws
    if 'ws_a' not in ws or need_hm > ws['cap_hm']:
        cap = max(25344, (need_hm + 127) // 128 * 128)
        ws['ws_a'] = torch.empty((4, cap, 2688), dtype=dtype, device=device)
        ws['cap_hm'] = cap
    return ws


def _spans(totals, bounded=False):
    src = dst = 0
    spans = []
    for total in totals:
        hm = (total + 1) // 2 if bounded and total >= 256 else total // 256 * 128
        spans.append((src, src + total, hm, dst))
        src += total
        dst += hm
    return spans


def _prep_spans(rows, bounded=False):
    wave = sys.modules.get('image_wave')
    layout = getattr(wave, '_layout', None)
    raw = (layout.get() or {}).get(rows) if layout is not None else None
    if raw is None:
        return _spans([rows], bounded) if 16384 <= rows < 32768 else None
    if not 1 <= len(raw) <= 3:
        return None
    spans = _spans([e-s for s, e, *_ in raw], bounded)
    if spans[-1][1] != rows or any((s, e) != sp[:2] or e <= s
                                   for (s, e, *_), sp in zip(raw, spans)):
        return None
    return spans


def _schedule(cores, images=1):
    if cores <= 20 and images in (2, 3):
        return (1, 6)
    return (3, 4) if cores <= 20 else (2, 3)


def install(attn):
    """Install once on an inference shard used exclusively by the packed projection."""
    import torch
    import torch_npu
    if hasattr(attn, '_h3_qkv_pack'):
        return True
    layer = attn.qkv_proj
    w = layer.weight
    if (w.device.type != 'npu' or w.dtype != torch.bfloat16 or w.shape != (10752, 5376)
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
    bounded = getattr(lib, 'STRASSEN_HALF_ALIGN', None) == 1
    raw = torch_npu.npu_format_cast(w.data, 2) if torch_npu.get_npu_format(w) == 29 else w.data
    use_strassen = os.getenv(STRASSEN_FLAG, '1') == '1'
    w.data = pack_strassen(raw) if use_strassen else pack(raw)

    # FC1 shares these buffers and can still launch on the full hardware grid.
    def strassen_prep(phase, *pargs):
        if phase == 'init':
            y, av_cores = pargs
            if (y.ndim != 2 or y.shape[1] != 5376 or not 0 < len(y) <= 98304
                    or not y.is_contiguous() or y.dtype != w.dtype or y.device != w.device):
                return None
            spans = _prep_spans(len(y), bounded)
            if not spans or not any(sp[2] for sp in spans):
                return None
            total_hm = sum(sp[2] for sp in spans)
            ws = _get_strassen_ws(w.device, w.dtype, hardware_cores, total_hm)
            lib.strassen_bpre((w, ws['ws_b']), av_cores)
            return dict(y_ptr=y.data_ptr(), y_len=len(y), spans=spans, ws=ws,
                        total_hm=total_hm, r_done=[0] * len(spans), launched=[not sp[2] for sp in spans])
        if phase == 'chunk':
            state, y, sl_stop, av_cores = pargs
            if state is None or state['y_ptr'] != y.data_ptr() or state['y_len'] != len(y):
                return
            ws = state['ws']
            for i, (s, e, hm, dst) in enumerate(state['spans']):
                done = state['r_done'][i]
                ready = hm if sl_stop >= e else min(hm, max(0, sl_stop - s - hm))
                if ready > done:
                    lib.strassen_apre((y, ws['ws_a']), ws['cap_hm'], s, dst, hm,
                                      av_cores, done, ready - done, *((e - s,) if bounded else ()))
                    state['r_done'][i] = ready
                    state['launched'][i] = ready == hm

    def project_strassen(x, totals, tensors, meta, fp16):
        spans = _spans(totals, bounded)
        state = getattr(x, '_h3_strassen_state', None)
        if state is not None:
            del x._h3_strassen_state
        total_hm = sum(sp[2] for sp in spans)
        if (state is not None and state['y_ptr'] == x.data_ptr() and state['y_len'] == len(x)
                and state['spans'] == spans and all(state['launched'])):
            ws = state['ws']
        else:
            state = None
            ws = _get_strassen_ws(w.device, w.dtype, hardware_cores, 0)
        args = (tensors + (ws['ws_tile'], ws['ws_a'], ws['ws_b']), meta,
                attn.q_norm.variance_epsilon, fp16, ws['cap_hm'], cores, *_schedule(cores, len(spans)))
        if state is None:
            return lib.pack(*args, 3)
        if total_hm:
            lib.pack(*args, 1)
            if 'strassen' not in _seen:
                print(f'[H3] Strassen-Winograd QKV active imgs={len(spans)} cores={cores}', flush=True)
                _seen.add('strassen')
        need_tail = any(not sp[2] for sp in spans) if bounded else meta[2] > 2 * total_hm
        if need_tail:
            lib.pack(*args, 2)

    if use_strassen:
        attn._h3_strassen_prep = strassen_prep

    def project(x, table, requests, v_fp16=True):
        """Input rows are concatenated unpadded requests (total, used, pad).
        Q/K use Laser scaling. V is scaled FP16 for Laser or unscaled BF16.
        Returns one tuple of contiguous [1,28,pad,128] views per request.
        """
        if not 1 <= len(requests) <= 3:
            raise ValueError('expected one to three requests')
        ends, totals, valid = [], [], []
        m = 0
        for total, used, pad in requests:
            if not (0 < used <= total <= pad and pad % 128 == 0):
                raise ValueError('invalid request boundaries')
            m += pad
            ends.append(m)
            totals.append(total)
            valid.append(used)
        qw, kw = attn.q_norm.weight, attn.k_norm.weight
        rows = sum(totals)
        if (m > 98304 or x.shape != (rows, 5376) or table.shape != (rows, 96)
                or qw.shape != (128,) or kw.shape != (128,)
                or any(t.device != w.device or t.dtype != w.dtype or not t.is_contiguous()
                       for t in (x, table, qw, kw))):
            raise ValueError('invalid CATLASS QKV inputs')
        if 'active' not in _seen:
            print(f'[H3] CATLASS QKV+Pack active rows={rows} padded={m} cores={cores}', flush=True)
            _seen.add('active')
        missing = 3-len(ends)
        meta = tuple(ends + [m]*missing + totals + [0]*missing + valid + [0]*missing)
        q = x.new_empty((m*28, 128))
        k = torch.empty_like(q)
        v = torch.empty_like(q, dtype=torch.float16 if int(v_fp16) else torch.bfloat16)
        tensors = (x, w, qw, kw, table, q, k, v)
        if use_strassen:
            project_strassen(x, totals, tensors, meta, int(v_fp16))
        else:
            ws = x.new_empty((hardware_cores, 2, 128, 256))
            lib.launch(tensors + (ws,), meta, attn.q_norm.variance_epsilon, int(v_fp16))
        return tuple(tuple(t[(end-pad)*28:end*28].view(1, 28, pad, 128)
                           for t in (q, k, v)) for end, (_, _, pad) in zip(ends, requests))

    def fallback(x):
        # qkv_proj returns (projection, bias) even on the warmup path.
        if 'fallback' not in _seen:
            print(f'[H3] CATLASS QKV+Pack fallback shape={tuple(x.shape)}', flush=True)
            _seen.add('fallback')
        y = torch.mm(x.reshape(-1, 5376), (unpack_strassen(w) if use_strassen else unpack(w)).t())
        return y.view(*x.shape[:-1], 10752), None

    layer.forward = fallback
    attn._h3_qkv_pack = project
    return True


if __name__ == '__main__':
    assert load(build=True) is not None
