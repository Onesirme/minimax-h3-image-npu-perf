"""Chunked TP2 output projections on unquantized BF16 weights."""
from functools import wraps

import torch
import torch.distributed as dist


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


def enable_overlap(pipeline, chunks):
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if getattr(pipeline, "_h3_chunked", False):
        return
    group = get_tp_group().device_group
    if dist.get_world_size(group) != 2:
        raise RuntimeError("H3_REDUCE_CHUNKS requires TP2")

    def wrap(layer):
        native = layer.forward

        @wraps(native)
        def run(x):
            if (torch.is_grad_enabled() or x.device.type != "npu"
                    or x.ndim != 2 or x.shape[0] < 16384 or x.dtype != torch.bfloat16
                    or layer.weight.dtype != x.dtype or not x.is_contiguous()
                    or layer.bias is not None or not layer.input_is_parallel
                    or not layer.reduce_results or layer.tp_size != 2
                    or not isinstance(layer.quant_method, UnquantizedLinearMethod)):
                return native(x)
            if not getattr(pipeline, "_h3_chunk_seen", False):
                print(f"[H3] async TP2 all_reduce chunks={chunks} rows={x.shape[0]}", flush=True)
                pipeline._h3_chunk_seen = True
            y = project_chunks(x, layer.weight,
                               lambda z: dist.all_reduce(z, group=group, async_op=True), chunks)
            return (y, None) if layer.return_bias else y

        layer.forward = run

    for block in pipeline.transformer.blocks:
        wrap(block.attn.out_proj)
        wrap(block.mlp.fc2)
    pipeline._h3_chunked = True
