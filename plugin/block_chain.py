"""Share a gate + RMSNorm kernel across consecutive H3 image DiT blocks."""
from contextvars import ContextVar
from functools import wraps

import torch


def install_chain(model, ops):
    # ControlNet adds its hints to individual block outputs and requires
    # materialized tensors. Never defer a residual on that path.
    enabled = ContextVar("h3_chain", default=False)
    original = model.forward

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
                x, h = ops.indexed_gate_rms_norm_scale_shift(*x, *args)
            else:
                h = ops.rms_norm_indexed_scale_shift(x, *args)
            h = block.attn(h, reference_kv_layer_index=block.layer_index, **attention)
            norm = block.norm2
            x, h = ops.indexed_gate_rms_norm_scale_shift(
                x, gate, h, norm.weight, shift2, scale2, idx, norm.variance_epsilon)
            h = block.mlp(h)
            if last:
                return ops.indexed_gate(x, gate2, h, idx)
            return x, gate2, h

        block.forward = run

    for i, block in enumerate(model.blocks):
        wrap(block, i == len(model.blocks) - 1)
    model.forward = transform
    print(f"[H3] chained gate + RMSNorm: {len(model.blocks)} blocks", flush=True)
