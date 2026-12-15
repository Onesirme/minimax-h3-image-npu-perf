"""Chunked TP2 output projections on unquantized BF16 weights."""
from contextvars import ContextVar
from functools import wraps

import atexit
import os

import torch
import torch.distributed as dist

import pad256

_PEER_MAX_CHUNKS = 20
_PEER_COLS = 5376
_PEER_DIAMOND = (10, 18, 24, 22, 16, 10)
_PEER_SMALL_LAST = (10, 18, 24, 24, 16, 8)


def adaptive_chunks(rows, configured):
    # Keep solo 4K tails away from small-M split-K kernels.
    return min(configured, 4) if rows <= 20000 else configured


def p2p_enabled():
    return os.getenv("H3_P2P_GATE", "0") == "1"


def peer_hbm_enabled():
    return os.getenv("H3_PEER_HBM", "1") == "1"


def p2p_chunks(rows, is_fc2=False):
    if rows <= 20000:
        return max(1, int(os.getenv("H3_P2P_CHUNKS_B1", "2")))
    if rows <= 35000:
        key = "H3_P2P_CHUNKS_B2_FC2" if is_fc2 else "H3_P2P_CHUNKS_B2_OUT"
        return max(1, int(os.getenv(key, os.getenv("H3_P2P_CHUNKS_B2", "3"))))
    key = "H3_P2P_CHUNKS_B3_FC2" if is_fc2 else "H3_P2P_CHUNKS_B3_OUT"
    return max(1, int(os.getenv(key, os.getenv("H3_P2P_CHUNKS_B3", "4"))))


def peer_hbm_slices(n, chunks, taper=False, *, weights=_PEER_DIAMOND):
    """256-aligned row slices for Direct Peer-HBM overlap (uniform or tapered)."""
    chunks = max(1, min(_PEER_MAX_CHUNKS, int(chunks)))
    if not taper or chunks <= 1:
        size = (n + chunks * 256 - 1) // (chunks * 256) * 256
        return [slice(j, min(j + size, n)) for j in range(0, n, size)]

    def integral(p):
        i = int(p)
        return sum(weights[:i]) + (weights[i] * (p - i) if i < 6 else 0)

    ends = [0] + [round(n * integral(j * 6 / chunks) / 25600) * 256 for j in range(1, chunks)] + [n]
    slices = []
    prev = 0
    for e in ends[1:]:
        e = min(n, max(prev, e))
        if e > prev:
            slices.append(slice(prev, e))
            prev = e
    if prev < n:
        if slices:
            slices[-1] = slice(slices[-1].start, n)
        else:
            slices.append(slice(0, n))
    return slices


def peer_hbm_plan(n, is_fc2=False, full_aiv=48):
    """Select chunks, overlap cores and tail cores for the active AIV quota."""
    full_aiv = max(1, int(full_aiv))
    batch = 3 if n > 35000 else 2 if n > 20000 else 1
    limited = full_aiv <= 40
    weights = _PEER_DIAMOND
    if is_fc2 and batch == 3:
        op = "FC2"
        chunks, mid = (20, 8) if limited else (10, 10)
        tapered = True
        if limited and "H3_PEER_FC2_TAPER" not in os.environ:
            weights = _PEER_SMALL_LAST
    elif is_fc2:
        op = "FC2"
        mid = 8
        tapered = limited and batch == 2
        chunks = 18 if tapered else (6, 10)[batch - 1]
    else:
        op = "OUT"
        wide_b2 = batch == 2 and not limited
        mid = 20 if wide_b2 else 16
        tapered = batch != 3 and not wide_b2
        chunks = 8 if batch == 1 else 14 if wide_b2 else 16

    chunks = max(1, int(os.getenv(f"H3_PEER_CHUNKS_B{batch}_{op}", str(chunks))))
    mid = int(os.getenv(f"H3_PEER_{op}_AIV", str(mid)))
    taper = os.getenv(f"H3_PEER_{op}_TAPER", "1" if tapered else "0")
    if batch == 2:
        taper = os.getenv(f"H3_PEER_TAPER_{op}", taper)
    slices = peer_hbm_slices(n, chunks, taper=taper == "1", weights=weights)
    return slices, max(1, min(full_aiv, mid)), full_aiv


class PeerHBMContext:
    """Zero-copy Direct Peer-HBM ping-pong buffers + CANN hardware cross-die notifies."""

    def __init__(self, lib, loc_bufs, peer_ptrs, peer_keys, my_ready, peer_ready,
                 my_done, peer_done, full_aiv, max_rows):
        self.lib = lib
        self.loc_bufs = loc_bufs
        self.peer_ptrs = peer_ptrs
        self.peer_keys = peer_keys
        self.my_ready = my_ready
        self.peer_ready = peer_ready
        self.my_done = my_done
        self.peer_done = peer_done
        self.full_aiv = full_aiv
        self.max_rows = max_rows
        self.used = [False, False]
        self.ping = 0
        self.evs = [torch.npu.Event() for _ in range(_PEER_MAX_CHUNKS)]
        self.ev_done = torch.npu.Event()
        self.ev_start = torch.npu.Event()

    def close(self):
        for h in self.my_done + self.peer_done:
            if h:
                try:
                    self.lib.destroy_notify(h)
                except Exception:
                    pass
        for row in self.my_ready + self.peer_ready:
            for h in row:
                if h:
                    try:
                        self.lib.destroy_notify(h)
                    except Exception:
                        pass
        for k in self.peer_keys:
            if k:
                try:
                    self.lib.close_ipc_mem(k)
                except Exception:
                    pass
        self.my_done = []
        self.peer_done = []
        self.my_ready = []
        self.peer_ready = []
        self.peer_keys = []
        self.loc_bufs = []

    def can_run(self, r, g, w, shift, scale, idx):
        if (r.ndim != 2 or len(r) <= 0 or len(r) > self.max_rows
                or r.shape[1] != _PEER_COLS or r.dtype != torch.bfloat16
                or not r.is_contiguous() or r.device.type != "npu"):
            return False
        if (w.shape != (_PEER_COLS,) or w.dtype != torch.bfloat16
                or not w.is_contiguous() or w.device != r.device):
            return False
        if (idx.shape != (len(r),) or idx.dtype not in (torch.int32, torch.int64)
                or not idx.is_contiguous() or idx.device != r.device):
            return False
        for t in (g, shift, scale):
            if (t.ndim != 2 or t.shape[1] != _PEER_COLS or t.dtype != torch.bfloat16
                    or t.device != r.device or t.stride(1) != 1 or t.stride(0) % 16 != 0):
                return False
        return True

    @classmethod
    def try_create(cls, group, obj_group=None, max_rows=None):
        if (not peer_hbm_enabled() or os.getenv("H3_ASCENDC", "1") != "1"
                or os.getenv("H3_ASCENDC_GATE_P2P", "1") != "1"):
            return None
        comm_group = obj_group if obj_group is not None else group
        rank = dist.get_rank(group)
        peer = 1 - rank

        # Phase 1: check local library & device eligibility symmetrically across both ranks.
        lib = None
        my_dev = -1
        full_aiv = 0
        ok1 = False
        try:
            import ascendc_runtime
            lib = ascendc_runtime.load()
            req = ("can_access_peer", "enable_peer_access", "alloc_ipc_bf16", "import_ipc_mem",
                   "create_export_notify", "import_notify", "queued_record_notify",
                   "queued_wait_notify", "queued_gate_p2p_peer")
            if lib is not None and all(hasattr(lib, fn) for fn in req):
                my_dev = int(torch.npu.current_device())
                full_aiv = ascendc_runtime.aiv_count(my_dev)
                ok1 = full_aiv > 0 and lib.PEER_MAX_CHUNKS == _PEER_MAX_CHUNKS
        except Exception:
            ok1 = False
        g1 = [None, None]
        dist.all_gather_object(g1, {"ok": ok1, "dev": my_dev, "aiv": full_aiv}, group=comm_group)
        if not all(x and x["ok"] for x in g1) or g1[0]["aiv"] != g1[1]["aiv"]:
            return None
        peer_dev = int(g1[peer]["dev"])
        if my_dev == peer_dev:
            return None

        # Phase 2: check peer access & export local IPC ping-pong buffers + hardware notifies.
        rows_cap = int(max_rows if max_rows is not None else os.getenv("H3_PEER_HBM_MAX_ROWS", "51200"))
        use_sio = 1 if os.getenv("H3_PEER_HBM_SIO", "1") == "1" else 0
        loc_bufs = []
        loc_keys = []
        attr_rcs = []
        my_ready = [[0] * _PEER_MAX_CHUNKS for _ in range(2)]
        my_ready_keys = [[""] * _PEER_MAX_CHUNKS for _ in range(2)]
        my_done = [0, 0]
        my_done_keys = ["", ""]
        ok2 = False
        try:
            if int(lib.can_access_peer(my_dev, peer_dev)) == 1:
                for _ in range(2):
                    buf, key, arc = lib.alloc_ipc_bf16(rows_cap, _PEER_COLS, my_dev, use_sio)
                    loc_bufs.append(buf)
                    loc_keys.append(key)
                    attr_rcs.append(int(arc))
                for b in range(2):
                    dh, dk = lib.create_export_notify()
                    my_done[b] = dh
                    my_done_keys[b] = dk
                    for c in range(_PEER_MAX_CHUNKS):
                        rh, rk = lib.create_export_notify()
                        my_ready[b][c] = rh
                        my_ready_keys[b][c] = rk
                ok2 = True
        except Exception as exc:
            print(f"[H3] peer_hbm_gate export fallback rank={rank}: {exc}", flush=True)
            ok2 = False

        def cleanup_local():
            for h in my_done:
                if h and lib is not None and hasattr(lib, "destroy_notify"):
                    try:
                        lib.destroy_notify(h)
                    except Exception:
                        pass
            for row in my_ready:
                for h in row:
                    if h and lib is not None and hasattr(lib, "destroy_notify"):
                        try:
                            lib.destroy_notify(h)
                        except Exception:
                            pass
            loc_bufs.clear()

        g2 = [None, None]
        payload2 = {"ok": ok2, "max_rows": rows_cap, "bufs": loc_keys,
                    "ready": my_ready_keys, "done": my_done_keys}
        dist.all_gather_object(g2, payload2, group=comm_group)
        if not all(x and x["ok"] for x in g2) or g2[0]["max_rows"] != g2[1]["max_rows"]:
            cleanup_local()
            return None

        # Phase 3: enable peer access and import peer IPC memory & hardware notifies.
        peer_info = g2[peer]
        peer_ptrs = []
        peer_keys = []
        peer_ready = [[0] * _PEER_MAX_CHUNKS for _ in range(2)]
        peer_done = [0, 0]
        ok3 = False
        try:
            rc = int(lib.enable_peer_access(peer_dev))
            if rc != 0:
                raise RuntimeError(f"aclrtDeviceEnablePeerAccess({peer_dev}) rc={rc}")
            for pk in peer_info["bufs"]:
                peer_ptrs.append(int(lib.import_ipc_mem(pk)))
                peer_keys.append(pk)
            for b in range(2):
                peer_done[b] = int(lib.import_notify(peer_info["done"][b]))
                for c in range(_PEER_MAX_CHUNKS):
                    peer_ready[b][c] = int(lib.import_notify(peer_info["ready"][b][c]))
            ok3 = True
        except Exception as exc:
            print(f"[H3] peer_hbm_gate import fallback rank={rank}: {exc}", flush=True)
            ok3 = False

        g3 = [None, None]
        dist.all_gather_object(g3, ok3, group=comm_group)
        if not all(g3):
            for h in peer_done:
                if h and hasattr(lib, "destroy_notify"):
                    try:
                        lib.destroy_notify(h)
                    except Exception:
                        pass
            for row in peer_ready:
                for h in row:
                    if h and hasattr(lib, "destroy_notify"):
                        try:
                            lib.destroy_notify(h)
                        except Exception:
                            pass
            for pk in peer_keys:
                if pk and hasattr(lib, "close_ipc_mem"):
                    try:
                        lib.close_ipc_mem(pk)
                    except Exception:
                        pass
            cleanup_local()
            return None

        print(f"[H3] peer_hbm_gate active rank={rank} dev={my_dev}->{peer_dev} aiv={full_aiv} "
              f"max_rows={rows_cap} sio={use_sio} attr_rc={attr_rcs}", flush=True)
        ctx = cls(lib, loc_bufs, peer_ptrs, peer_keys, my_ready, peer_ready,
                  my_done, peer_done, full_aiv, rows_cap)
        atexit.register(ctx.close)
        return ctx


def project_chunks(x, weight, reduce_async, chunks, mm_fn=None, out_dim=None):
    # Keep the output alive until HCCL finishes all disjoint row ranges.
    size = (len(x) + chunks * 256 - 1) // (chunks * 256) * 256
    out = x.new_empty((len(x), weight.shape[0] if out_dim is None else out_dim))
    pending = []
    try:
        for rows, local in zip(x.split(size), out.split(size)):
            if mm_fn is not None:
                mm_fn(rows, local)
            else:
                torch.mm(rows, weight.t(), out=local)
            pending.append(reduce_async(local))
    finally:
        for work in pending:
            work.wait()
    return out


consumer = ContextVar("h3_gate_consumer", default=None)


def gate_enabled():
    return (all(os.getenv(k) == "1" for k in ("H3_GATE_OVERLAP", "H3_GATE_PAD", "H3_CHAIN"))
            and max(1, int(os.getenv("H3_REDUCE_CHUNKS", "12"))) >= 2)


_probe_counts = {}


def mem_probe(rank, stage):
    n = _probe_counts.get(stage, 0)
    if n >= 2:
        return
    _probe_counts[stage] = n + 1
    allocated = torch.npu.memory_allocated()
    reserved = torch.npu.memory_reserved()
    print(f"[H3] mem_probe rank={rank} stage={stage} alloc={allocated/2**20:.0f}MiB "
          f"res={reserved/2**20:.0f}MiB", flush=True)


def maybe_trim_reserved(rank, stage, limit_gib=52.0):
    res = torch.npu.memory_reserved()
    if res > int(limit_gib * (1 << 30)):
        alloc = torch.npu.memory_allocated()
        torch.npu.empty_cache()
        after = torch.npu.memory_reserved()
        print(f"[H3] trim_reserved rank={rank} stage={stage} alloc={alloc/2**20:.0f}MiB "
              f"res={res/2**20:.0f}->{after/2**20:.0f}MiB", flush=True)


def warm_wave3_gate(args, chunks):
    """Compile the full and tail gate grids on the first solo 4K forward."""
    import gate_pad

    r, g, w, shift, scale, idx, eps = args
    rows = 3 * 16528
    size = (rows + chunks * 256 - 1) // (chunks * 256) * 256
    grids = sorted({size, (rows - 1) % size + 1}, reverse=True)
    # Use actual activation and index strides, discard both scratch outputs.
    if len(r) < size:
        return False
    o, y = torch.empty_like(r[:size]), torch.empty_like(r[:size])
    if p2p_enabled() and hasattr(gate_pad, "p2p_gate_into"):
        p2p_grids = set()
        for w_rows, w_ch in ((3 * 16528, p2p_chunks(3 * 16528, False)),
                             (3 * 16528, p2p_chunks(3 * 16528, True)),
                             (2 * 16528, p2p_chunks(2 * 16528, False)),
                             (2 * 16528, p2p_chunks(2 * 16528, True))):
            sz = (w_rows + w_ch * 256 - 1) // (w_ch * 256) * 256
            for gn in (sz, (w_rows - 1) % sz + 1):
                if gn <= len(r):
                    p2p_grids.add(gn)
        p2p_list = sorted(p2p_grids, reverse=True)
        max_n = max(p2p_list) if p2p_list else size
        po = o if len(o) >= max_n else torch.empty_like(r[:max_n])
        py = y if len(y) >= max_n else torch.empty_like(r[:max_n])
        for n in p2p_list:
            gate_pad.p2p_gate_into(r[:n], g, r[:n], r[:n], w, shift, scale, idx[:n], eps, po[:n], py[:n])
        print(f"[H3] p2p_gate warmup rows={rows} grids={p2p_list}", flush=True)
        return True
    for n in grids:
        gate_pad.padded_norm_into(r[:n], g, r[:n], w, shift, scale, idx[:n], eps, o[:n], y[:n])
    print(f"[H3] gate_pad warmup rows={rows} grids={grids}", flush=True)
    return True


def project_gated(x, weight, reduce_async, chunks, args, side, mm_fn=None):
    from gate_pad import padded_norm_into

    r, g, w, shift, scale, idx, eps = args
    size = (len(x) + chunks * 256 - 1) // (chunks * 256) * 256
    buf, o = torch.empty_like(r), torch.empty_like(r)
    # Only the output of the attention projection feeds FC1.
    y = pad256.gate_output(r) if x.shape[1] == 3584 and pad256.enabled(r) else torch.empty_like(r)
    main = torch.npu.current_stream()
    pending = []
    side.wait_stream(main)
    try:
        for start in range(0, len(x), size):
            sl = slice(start, start + size)
            if mm_fn is not None:
                mm_fn(x[sl], buf[sl])
            else:
                torch.mm(x[sl], weight.t(), out=buf[sl])
            pending.append(reduce_async(buf[sl]))
            with torch.npu.stream(side):
                pending[-1].wait()
                padded_norm_into(r[sl], g, buf[sl], w, shift, scale, idx[sl], eps, o[sl], y[sl])
    except BaseException:
        side.synchronize()
        raise
    finally:
        main.wait_stream(side)
    return o, y


def _get_p2p_scratch(scratch, r):
    if scratch is None:
        return torch.empty_like(r), torch.empty_like(r)
    n, d = r.shape
    pair = scratch.get("pair")
    if (pair is None or pair[0].shape[0] < n or pair[0].shape[1] != d
            or pair[0].dtype != r.dtype or pair[0].device != r.device):
        scratch.clear()
        loc = torch.empty_like(r)
        peer = torch.empty_like(r)
        scratch["pair"] = (loc, peer)
        return loc, peer
    return pair[0][:n], pair[1][:n]


def p2p_slices(n, chunks, is_fc2=False):
    """Non-uniform 256-aligned chunk slices tailored to mm vs p2p+gate balance."""
    if os.getenv("H3_P2P_TAPER", "1") != "1" or n <= 20000:
        size = (n + chunks * 256 - 1) // (chunks * 256) * 256
        return [slice(start, min(start + size, n)) for start in range(0, n, size)]
    if n > 35000:
        # B=3: fc2 is compute-bound (tapered 6), out_proj is balanced (diamond 6)
        weights = (34, 24, 18, 12, 8, 4) if is_fc2 else (10, 18, 24, 22, 16, 10)
    else:
        # B=2: fc2 tapered 5, out_proj uniform 4
        weights = (38, 26, 18, 12, 6) if is_fc2 else (1, 1, 1, 1)
    total_w = sum(weights)
    slices, pos = [], 0
    for i, wt in enumerate(weights):
        end = n if i == len(weights) - 1 else min(n, pos + max(256, int(round(n * wt / total_w / 256.0)) * 256))
        if end > pos:
            slices.append(slice(pos, end))
            pos = end
    if pos < n:
        slices[-1] = slice(slices[-1].start, n)
    return slices


def p2p_overlap_cores(is_fc2=False, n=0):
    """Absolute HBM-BW AIV budget for overlapped chunks (safe & optimal on both 48-AIV 9382 and 40-AIV 9362)."""
    if os.getenv("H3_P2P_AIV_THROTTLE", "1") != "1":
        return None
    try:
        from ascendc_runtime import aiv_count
        full = aiv_count()
    except Exception:
        return None
    if full <= 0:
        return None
    # Verified on 40-AIV & 48-AIV TP2 audit (f9b757.log): avoids the 10-core fc2 & 14-core out_proj cliffs on 9362.
    target = (12 if n > 35000 else 14) if is_fc2 else (20 if n > 35000 else 16)
    return max(1, min(full, target))


def _fused_spans(state, slices):
    if state is None:
        return None
    spans = state["spans"]
    # All partner rows must already have been written by a previous side-stream launch.
    if not 1 <= len(spans) <= 3 or max(sl.stop - sl.start for sl in slices) > min(
            hm for _, _, hm, _ in spans):
        return None
    return tuple(v for s, _, hm, dst in spans for v in (s, hm, dst)) + (0, 0, 0) * (3 - len(spans))


def project_gated_peer(x, weight, args, side, peer_ctx, mm_fn=None, post_cb=None):
    """Zero-copy Direct Peer-HBM overlap with CANN hardware cross-die notifies."""
    n = len(x)
    is_fc2 = x.shape[1] != 3584
    slices, av_mid, av_tail = peer_hbm_plan(n, is_fc2=is_fc2, full_aiv=peer_ctx.full_aiv)
    bi = peer_ctx.ping & 1
    peer_ctx.ping += 1
    loc = peer_ctx.loc_bufs[bi][:n]
    peer_ptr = peer_ctx.peer_ptrs[bi]
    lib = peer_ctx.lib
    evs = peer_ctx.evs
    ev_done = peer_ctx.ev_done
    my_ready = peer_ctx.my_ready[bi]
    peer_ready = peer_ctx.peer_ready[bi]

    if args is None:  # Last FC2 only needs the BF16 peer sum before indexed_gate.
        o = x.new_empty((n, _PEER_COLS))
    else:
        r, g, w, shift, scale, idx, eps = args
        o = torch.empty_like(r)
        # Only the output of the attention projection feeds FC1.
        y = pad256.gate_output(r) if not is_fc2 and pad256.enabled(r) else torch.empty_like(r)
        step_i = idx.element_size() // 4
        gs, hs, ss = g.stride(0), shift.stride(0), scale.stride(0)
        eps_f = float(eps)
    last = len(slices) - 1
    main = torch.npu.current_stream()
    done_recorded = False
    try:
        if post_cb is not None:
            peer_ctx.ev_start.record(main)
        if peer_ctx.used[bi]:
            lib.queued_wait_notify(peer_ctx.my_done[bi])
        for ci, sl in enumerate(slices):
            if mm_fn is not None:
                mm_fn(x[sl], loc[sl])
            else:
                torch.mm(x[sl], weight.t(), out=loc[sl])
            lib.queued_record_notify(peer_ready[ci])
            evs[ci].record(main)
        strassen_state = None
        # B2/B3 use the overlap AIV budget for B. Delay FC1 B until the first OUT gate.
        bpre_av = av_mid if n > 20000 else av_tail
        bpre_after = n > 20000 and not is_fc2
        with torch.npu.stream(side):
            if post_cb is not None and not bpre_after:
                side.wait_event(peer_ctx.ev_start)
                strassen_state = post_cb("init", y, bpre_av)
            for ci, sl in enumerate(slices):
                side.wait_event(evs[ci])
                lib.queued_wait_notify(my_ready[ci])
                av = av_tail if ci == last else av_mid
                peer = peer_ptr + sl.start * _PEER_COLS * 2
                rows = sl.stop - sl.start
                if args is None:
                    lib.queued_peer_add_bf16(av, (loc[sl], o[sl]), peer, rows * _PEER_COLS)
                    continue
                tensors = (r[sl], g, loc[sl], w, shift, scale, idx[sl], o[sl])
                lib.queued_gate_p2p_peer(av, (*tensors, y[sl]), peer, rows, step_i, eps_f, gs, hs, ss)
                if ci == 0 and post_cb is not None and bpre_after:
                    strassen_state = post_cb("init", y, bpre_av)
                if strassen_state is not None and ci < last:
                    post_cb("chunk", strassen_state, y, sl.stop, av_tail if is_fc2 else av_mid)
            lib.queued_record_notify(peer_ctx.peer_done[bi])
            if strassen_state is not None:
                post_cb("chunk", strassen_state, y, n, av_tail)
            ev_done.record(side)
            done_recorded = True
        if strassen_state is not None:
            y._h3_strassen_state = strassen_state
        peer_ctx.used[bi] = True
    except BaseException:
        side.synchronize()
        raise
    finally:
        if done_recorded:
            main.wait_event(ev_done)
    return o if args is None else (o, y)


def project_gated_p2p(x, weight, p2p_swap, chunks, args, side, scratch=None, comm=None, mm_fn=None):
    from gate_pad import p2p_gate_into

    r, g, w, shift, scale, idx, eps = args
    n = len(x)
    is_fc2 = x.shape[1] != 3584
    slices = p2p_slices(n, chunks, is_fc2=is_fc2)
    ov_cores = p2p_overlap_cores(is_fc2=is_fc2, n=n) if len(slices) > 1 and n > 20000 else None
    loc, peer_buf = _get_p2p_scratch(scratch, r)
    o = torch.empty_like(r)
    # Only the output of the attention projection feeds FC1.
    y = pad256.gate_output(r) if x.shape[1] == 3584 and pad256.enabled(r) else torch.empty_like(r)
    evs = None
    if comm is not None:
        evs = scratch.get("evs") if scratch is not None else None
        if evs is None or len(evs) < len(slices):
            evs = [torch.npu.Event() for _ in range(len(slices))]
            if scratch is not None:
                scratch["evs"] = evs
    main = torch.npu.current_stream()
    side.wait_stream(main)
    last = len(slices) - 1
    try:
        for ci, sl in enumerate(slices):
            if mm_fn is not None:
                mm_fn(x[sl], loc[sl])
            else:
                torch.mm(x[sl], weight.t(), out=loc[sl])
            if comm is not None:
                ev = evs[ci]
                ev.record(main)
                with torch.npu.stream(comm):
                    comm.wait_event(ev)
                    works = p2p_swap(loc[sl], peer_buf[sl])
            else:
                works = p2p_swap(loc[sl], peer_buf[sl])
            with torch.npu.stream(side):
                for wk in works:
                    wk.wait()
                c = None if ci == last else ov_cores
                if c is None:
                    p2p_gate_into(r[sl], g, loc[sl], peer_buf[sl], w, shift, scale, idx[sl], eps, o[sl], y[sl])
                else:
                    p2p_gate_into(r[sl], g, loc[sl], peer_buf[sl], w, shift, scale, idx[sl], eps, o[sl], y[sl], cores=c)
    except BaseException:
        side.synchronize()
        if comm is not None:
            comm.synchronize()
        raise
    finally:
        main.wait_stream(side)
    return o, y


def enable_overlap(pipeline, chunks):
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if getattr(pipeline, "_h3_chunked", False):
        return
    tp = get_tp_group()
    group = tp.device_group
    if dist.get_world_size(group) != 2:
        raise RuntimeError("H3_REDUCE_CHUNKS requires TP2")

    gated = gate_enabled() and chunks >= 2
    use_p2p = gated and p2p_enabled()
    peer_rank = dist.get_global_rank(group, 1 - dist.get_rank(group)) if use_p2p else -1
    peer_ctx = None
    peer_init_done = not (use_p2p and peer_hbm_enabled())
    obj_group = (getattr(tp, "cpu_group", None) or group) if use_p2p else None
    comm_stream = None
    p2p_scratch = {}
    seen = set()
    logged_chunks = set()
    warm_gate = gated and os.getenv("H3_WAVE") == "3"

    def p2p_swap(send_t, recv_t):
        return dist.batch_isend_irecv([
            dist.P2POp(dist.isend, send_t, peer_rank, group=group),
            dist.P2POp(dist.irecv, recv_t, peer_rank, group=group),
        ])

    def wrap(layer, name):
        native = layer.forward
        is_fc2 = name == "fc2"

        @wraps(native)
        def run(x):
            nonlocal warm_gate, peer_ctx, peer_init_done, comm_stream
            mm_fn = getattr(layer, "_h3_m25_mm", None)
            w_shape = getattr(layer, "_h3_m25_shape", layer.weight.shape)
            if (torch.is_grad_enabled() or x.device.type != "npu"
                    or x.ndim != 2 or x.shape[0] < 16384 or x.dtype != torch.bfloat16
                    or layer.weight.dtype != x.dtype or not x.is_contiguous()
                    or layer.bias is not None or not layer.input_is_parallel
                    or not layer.reduce_results or layer.tp_size != 2
                    or not isinstance(layer.quant_method, UnquantizedLinearMethod)):
                if mm_fn is not None:
                    # Safe fallback for small-M (e.g. warmup S=600) or non-standard shapes with M25 packed weights
                    if (not torch.is_grad_enabled() and x.device.type == "npu" and x.ndim == 2
                            and x.dtype == torch.bfloat16 and x.is_contiguous()
                            and x.shape[1] == w_shape[1] and len(x) > 0):
                        y = x.new_empty((len(x), w_shape[0]))
                        mm_fn(x, y)
                    else:
                        w2d = layer._h3_m25_unpack()
                        y = torch.matmul(x, w2d.t())
                    if layer.reduce_results:
                        dist.all_reduce(y, group=group)
                    return (y, None) if layer.return_bias else y
                return native(x)
            actual = adaptive_chunks(len(x), chunks)
            if actual not in logged_chunks:
                print(f"[H3] async TP2 all_reduce chunks={actual} rows={x.shape[0]}", flush=True)
                logged_chunks.add(actual)
            ctx = consumer.get() if gated else None
            if ctx is not None and ctx[0] is layer and w_shape == (5376, x.shape[1]):
                if ctx[1] is None and is_fc2 and peer_ctx is not None and len(x) <= peer_ctx.max_rows:
                    out = project_gated_peer(x, layer.weight, None, ctx[2], peer_ctx, mm_fn=mm_fn)
                    return (out, None) if layer.return_bias else out
                args = ctx[1]() if ctx[1] is not None else None
                if args is not None and len(args[0]) == len(x):
                    if warm_gate and len(x) < 32768:
                        if warm_wave3_gate(args, chunks):
                            warm_gate = False
                            mem_probe(pipeline._dit_rank, "warm_wave3_gate")
                            torch.npu.empty_cache()
                            mem_probe(pipeline._dit_rank, "after_empty_cache")
                    if use_p2p:
                        if not peer_init_done:
                            peer_init_done = True
                            peer_ctx = PeerHBMContext.try_create(group, obj_group=obj_group)
                            pipeline._h3_peer_ctx = peer_ctx
                        if peer_ctx is not None and peer_ctx.can_run(
                                args[0], args[1], args[2], args[3], args[4], args[5]):
                            pair = project_gated_peer(x, layer.weight, args, ctx[2], peer_ctx, mm_fn=mm_fn, post_cb=(ctx[3] if len(ctx) > 3 else None))
                            if "tp_active" not in seen:
                                sls, av_m, av_t = peer_hbm_plan(len(x), is_fc2=is_fc2, full_aiv=peer_ctx.full_aiv)
                                print(f"[H3] peer_hbm_overlap {name} chunks={len(sls)} rows={len(x)} "
                                      f"aiv={av_m}/{av_t}", flush=True)
                                seen.add("tp_active")
                            return (pair, None) if layer.return_bias else pair
                        if comm_stream is None:
                            comm_stream = torch.npu.Stream()
                        p_ch = p2p_chunks(len(x), is_fc2=is_fc2)
                        pair = project_gated_p2p(x, layer.weight, p2p_swap, p_ch, args, ctx[2], p2p_scratch,
                                                 comm=comm_stream, mm_fn=mm_fn)
                        if "p2p_active" not in seen:
                            print(f"[H3] p2p_gate_overlap {name} chunks={p_ch} rows={len(x)}", flush=True)
                            seen.add("p2p_active")
                        return (pair, None) if layer.return_bias else pair
                    pair = project_gated(x, layer.weight,
                                         lambda z: dist.all_reduce(z, group=group, async_op=True),
                                         actual, args, ctx[2], mm_fn=mm_fn)
                    if "gate_active" not in seen:
                        print(f"[H3] gate_overlap {name} chunks={actual} rows={len(x)}", flush=True)
                        seen.add("gate_active")
                    return (pair, None) if layer.return_bias else pair
            y = project_chunks(x, layer.weight,
                               lambda z: dist.all_reduce(z, group=group, async_op=True), actual, mm_fn=mm_fn, out_dim=w_shape[0])
            return (y, None) if layer.return_bias else y

        layer.forward = run

    for block in pipeline.transformer.blocks:
        wrap(block.attn.out_proj, "out_proj")
        wrap(block.mlp.fc2, "fc2")
    pipeline._h3_peer_ctx = peer_ctx
    pipeline._h3_chunked = True