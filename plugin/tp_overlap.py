"""Chunked TP2 output projections on unquantized BF16 weights."""
from functools import wraps

import torch
import torch.distributed as dist


def project_chunks(x, project, reduce_async, chunks):
    # Each collective owns a different output tensor. HCCL waits on its
    # producing stream, while that stream queues the following projection.
    buffers = []
    pending = []
    try:
        for rows in x.chunk(chunks, dim=0):
            local = project(rows)
            buffers.append(local)
            pending.append(reduce_async(local))
    finally:
        for work in pending:
            work.wait()
    return torch.cat(buffers, dim=0)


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
            if (not getattr(pipeline, "_h3_wave_active", False)
                    or x.ndim != 2 or x.shape[0] < 4096 or x.dtype != torch.bfloat16
                    or layer.bias is not None or not layer.input_is_parallel
                    or not layer.reduce_results or layer.tp_size != 2
                    or not isinstance(layer.quant_method, UnquantizedLinearMethod)):
                return native(x)
            if not getattr(pipeline, "_h3_chunk_seen", False):
                print(f"[H3] async TP2 all_reduce chunks={chunks} rows={x.shape[0]}", flush=True)
                pipeline._h3_chunk_seen = True
            y = project_chunks(x, lambda z: layer.quant_method.apply(layer, z, None),
                               lambda z: dist.all_reduce(z, group=group, async_op=True), chunks)
            return (y, None) if layer.return_bias else y

        layer.forward = run

    for block in pipeline.transformer.blocks:
        wrap(block.attn.out_proj)
        wrap(block.mlp.fc2)
    pipeline._h3_chunked = True
