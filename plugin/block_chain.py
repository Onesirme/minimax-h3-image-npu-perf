"""Share a gate + RMSNorm kernel across consecutive H3 image DiT blocks."""

from contextvars import ContextVar
from functools import wraps
import os

import torch


def gate_impl(native, optimized):
    seen = False

    def apply(r, g, b, w, shift, scale, idx, eps):
        nonlocal seen
        if (
            r.device.type != "npu"
            or r.dtype != torch.bfloat16
            or not r.is_contiguous()
            or r.ndim != 2
            or r.shape[1] != 5376
            or not 1 <= len(r) <= 65535
            or w.shape != (5376,)
            or not w.is_contiguous()
            or b.shape != r.shape
            or idx.shape != (len(r),)
            or any(t.ndim != 2 or t.shape[1] != 5376 or t.stride(1) != 1 for t in (g, b, shift, scale))
        ):
            return native(r, g, b, w, shift, scale, idx, eps)
        if not seen:
            print(f"[H3] compact gate, FP32 reduction width 8192, rows={len(r)}", flush=True)
            seen = True
        return optimized(r, g, b, w, shift, scale, idx, eps)

    return apply


def install_chain(model, ops):
    # ControlNet adds its hints to individual block outputs and requires
    # materialized tensors. Never defer a residual on that path.
    enabled = ContextVar("h3_chain", default=False)
    original = model.forward
    gate_norm = ops.indexed_gate_rms_norm_scale_shift
    if os.getenv("H3_GATE_PAD") == "1":
        from gate_pad import padded_norm

        gate_norm = gate_impl(gate_norm, padded_norm)

    @wraps(original)
    def transform(**kwargs):
        marker = enabled.set(kwargs.get("control_rows") is None and not torch.is_grad_enabled())
        try:
            return original(**kwargs)
        finally:
            enabled.reset(marker)

    def wrap(block, last):
        native = block.forward

        @wraps(native)
        def run(x, *, t_emb, combined_indices, **attention):
            idx = combined_indices
            if not enabled.get() or (not isinstance(x, tuple) and x.dtype != torch.bfloat16):
                return native(x, t_emb=t_emb, combined_indices=idx, **attention)
            shift, scale, gate, shift2, scale2, gate2 = block.adaln_proj(t_emb)
            norm = block.norm1
            args = (norm.weight, shift, scale, idx, norm.variance_epsilon)
            if isinstance(x, tuple):
                # Same BF16 round trip as indexed_gate, then FP32 normalization.
                x, h = gate_norm(*x, *args)
            else:
                h = ops.rms_norm_indexed_scale_shift(x, *args)
            h = block.attn(h, reference_kv_layer_index=block.layer_index, **attention)
            norm = block.norm2
            x, h = gate_norm(x, gate, h, norm.weight, shift2, scale2, idx, norm.variance_epsilon)
            h = block.mlp(h)
            if last:
                return ops.indexed_gate(x, gate2, h, idx)
            return x, gate2, h

        block.forward = run

    for i, block in enumerate(model.blocks):
        wrap(block, i == len(model.blocks) - 1)
    model.forward = transform
    print(f"[H3] chained gate + RMSNorm: {len(model.blocks)} blocks", flush=True)
