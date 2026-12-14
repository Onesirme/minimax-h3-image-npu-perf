"""Chunked TP2 output projections on unquantized BF16 weights."""
from contextvars import ContextVar
from functools import wraps

import os

import torch
import torch.distributed as dist

import pad256


def adaptive_chunks(rows, configured):
    # Keep solo 4K tails away from small-M split-K kernels.
    return min(configured, 4) if rows <= 20000 else configured


def p2p_enabled():
    return os.getenv("H3_P2P_GATE", "0") == "1"


def p2p_chunks(rows, is_fc2=False):
    if rows <= 20000:
        return int(os.getenv("H3_P2P_CHUNKS_B1", "2"))
    if rows <= 35000:
        key = "H3_P2P_CHUNKS_B2_FC2" if is_fc2 else "H3_P2P_CHUNKS_B2_OUT"
        return int(os.getenv(key, os.getenv("H3_P2P_CHUNKS_B2", "3")))
    key = "H3_P2P_CHUNKS_B3_FC2" if is_fc2 else "H3_P2P_CHUNKS_B3_OUT"
    return int(os.getenv(key, os.getenv("H3_P2P_CHUNKS_B3", "4")))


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
            and int(os.getenv("H3_REDUCE_CHUNKS", "12")) >= 2)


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
    group = get_tp_group().device_group
    if dist.get_world_size(group) != 2:
        raise RuntimeError("H3_REDUCE_CHUNKS requires TP2")

    gated = gate_enabled() and chunks >= 2
    use_p2p = gated and p2p_enabled()
    peer_rank = dist.get_global_rank(group, 1 - dist.get_rank(group)) if use_p2p else -1
    comm_stream = torch.npu.Stream() if use_p2p else None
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
            nonlocal warm_gate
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
                args = ctx[1]()
                if args is not None and len(args[0]) == len(x):
                    if warm_gate and len(x) < 32768:
                        if warm_wave3_gate(args, chunks):
                            warm_gate = False
                            mem_probe(pipeline._dit_rank, "warm_wave3_gate")
                            torch.npu.empty_cache()
                            mem_probe(pipeline._dit_rank, "after_empty_cache")
                    if use_p2p:
                        p_ch = p2p_chunks(len(x), is_fc2=is_fc2)
                        pair = project_gated_p2p(x, layer.weight, p2p_swap, p_ch, args, ctx[2], p2p_scratch,
                                                 comm=comm_stream, mm_fn=mm_fn)
                        if (name, p_ch, "p2p") not in seen:
                            print(f"[H3] p2p_gate_overlap {name} chunks={p_ch} rows={len(x)}", flush=True)
                            seen.add((name, p_ch, "p2p"))
                        return (pair, None) if layer.return_bias else pair
                    pair = project_gated(x, layer.weight,
                                         lambda z: dist.all_reduce(z, group=group, async_op=True),
                                         actual, args, ctx[2], mm_fn=mm_fn)
                    if (name, actual) not in seen:
                        print(f"[H3] gate_overlap {name} chunks={actual} rows={len(x)}", flush=True)
                        seen.add((name, actual))
                    return (pair, None) if layer.return_bias else pair
            y = project_chunks(x, layer.weight,
                               lambda z: dist.all_reduce(z, group=group, async_op=True), actual, mm_fn=mm_fn, out_dim=w_shape[0])
            return (y, None) if layer.return_bias else y

        layer.forward = run

    for block in pipeline.transformer.blocks:
        wrap(block.attn.out_proj, "out_proj")
        wrap(block.mlp.fc2, "fc2")
    pipeline._h3_chunked = True
