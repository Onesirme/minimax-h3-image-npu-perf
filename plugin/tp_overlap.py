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


def project_chunks(x, weight, reduce_async, chunks):
    # Keep the output alive until HCCL finishes all disjoint row ranges.
    size = (len(x) + chunks * 256 - 1) // (chunks * 256) * 256
    out = x.new_empty((len(x), weight.shape[0]))
    pending = []
    try:
        for rows, local in zip(x.split(size), out.split(size)):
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
    from gate_pad import padded_norm_into

    r, g, w, shift, scale, idx, eps = args
    rows = 3 * 16528
    size = (rows + chunks * 256 - 1) // (chunks * 256) * 256
    grids = sorted({size, (rows - 1) % size + 1}, reverse=True)
    # Use actual activation and index strides, discard both scratch outputs.
    if len(r) < size:
        return False
    o, y = torch.empty_like(r[:size]), torch.empty_like(r[:size])
    for n in grids:
        padded_norm_into(r[:n], g, r[:n], w, shift, scale, idx[:n], eps, o[:n], y[:n])
    print(f"[H3] gate_pad warmup rows={rows} grids={grids}", flush=True)
    return True


def project_gated(x, weight, reduce_async, chunks, args, side):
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


def enable_overlap(pipeline, chunks):
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if getattr(pipeline, "_h3_chunked", False):
        return
    group = get_tp_group().device_group
    if dist.get_world_size(group) != 2:
        raise RuntimeError("H3_REDUCE_CHUNKS requires TP2")

    gated = gate_enabled() and chunks >= 2
    seen = set()
    logged_chunks = set()
    warm_gate = gated and os.getenv("H3_WAVE") == "3"

    def wrap(layer, name):
        native = layer.forward

        @wraps(native)
        def run(x):
            nonlocal warm_gate
            if (torch.is_grad_enabled() or x.device.type != "npu"
                    or x.ndim != 2 or x.shape[0] < 16384 or x.dtype != torch.bfloat16
                    or layer.weight.dtype != x.dtype or not x.is_contiguous()
                    or layer.bias is not None or not layer.input_is_parallel
                    or not layer.reduce_results or layer.tp_size != 2
                    or not isinstance(layer.quant_method, UnquantizedLinearMethod)):
                return native(x)
            actual = adaptive_chunks(len(x), chunks)
            if actual not in logged_chunks:
                print(f"[H3] async TP2 all_reduce chunks={actual} rows={x.shape[0]}", flush=True)
                logged_chunks.add(actual)
            ctx = consumer.get() if gated else None
            if ctx is not None and ctx[0] is layer and layer.weight.shape == (5376, x.shape[1]):
                args = ctx[1]()
                if args is not None and len(args[0]) == len(x):
                    if warm_gate and len(x) < 32768:
                        if warm_wave3_gate(args, chunks):
                            warm_gate = False
                            mem_probe(pipeline._dit_rank, "warm_wave3_gate")
                            torch.npu.empty_cache()
                            mem_probe(pipeline._dit_rank, "after_empty_cache")
                    pair = project_gated(x, layer.weight,
                                         lambda z: dist.all_reduce(z, group=group, async_op=True),
                                         actual, args, ctx[2])
                    if (name, actual) not in seen:
                        print(f"[H3] gate_overlap {name} chunks={actual} rows={len(x)}", flush=True)
                        seen.add((name, actual))
                    return (pair, None) if layer.return_bias else pair
            y = project_chunks(x, layer.weight,
                               lambda z: dist.all_reduce(z, group=group, async_op=True), actual)
            return (y, None) if layer.return_bias else y

        layer.forward = run

    for block in pipeline.transformer.blocks:
        wrap(block.attn.out_proj, "out_proj")
        wrap(block.mlp.fc2, "fc2")
    pipeline._h3_chunked = True
