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
            or not 1 <= len(r) <= 98304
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


class Prepared(tuple):
    """Residual, normalized activation and already evaluated AdaLN slices."""


def can_gate(x):
    return (not torch.is_grad_enabled() and x.device.type == "npu" and x.dtype == torch.bfloat16
            and x.ndim == 2 and x.shape[1] == 5376 and 16384 <= len(x) <= 98304
            and x.is_contiguous())


def gate_args(x, gate, norm, shift, scale, idx):
    w = norm.weight
    if (w.shape != (5376,) or not w.is_contiguous() or idx.shape != (len(x),)
            or idx.device != x.device or idx.dtype not in (torch.int32, torch.int64)
            or any(t.device != x.device or t.dtype != x.dtype for t in (w, gate, shift, scale))
            or any(t.ndim != 2 or t.shape[1] != 5376 or t.stride(1) != 1
                   for t in (gate, shift, scale))):
        return None
    return x, gate, w, shift, scale, idx, norm.variance_epsilon


def consume(module, layer, args, side, h, post_cb=None, **kwargs):
    from tp_overlap import consumer
    token = consumer.set((layer, args, side) if post_cb is None else (layer, args, side, post_cb))
    try:
        return module(h, **kwargs)
    finally:
        consumer.reset(token)


_logged_boundaries = set()


class FinalResidual(tuple):
    """Inputs to the last gated residual, consumed by the image head."""


def _boundary(lib, x, norm, shift, scale, idx, gate=None, branch=None):
    final = gate is not None
    y = torch.empty_like(x, dtype=torch.float32 if final else x.dtype)
    tensors = (x, gate if final else shift, branch if final else x, norm.weight,
               shift, scale, idx, y)
    from ascendc_runtime import clamp_cores
    cores = clamp_cores(lib.aiv(), x.device, "vector_core_num")
    lib.queued_boundary_norm(cores, tensors, norm.variance_epsilon, final)
    if final not in _logged_boundaries:
        stage = "final_norm/mod/PDD" if final else "AdaLN"
        print(f"[H3] M44 {stage} active (aiv={cores})", flush=True)
        _logged_boundaries.add(final)
    return y


def _install_head(model, ops):
    head = getattr(model, "final_layer", None)
    gather = getattr(model, "sp_gather", None)
    if (head is None or type(gather).__name__ != "MiniMaxH3SPGather"
            or getattr(gather, "_hook_registry", None) or gather._forward_hooks
            or gather._forward_pre_hooks or head.audio_out is not None
            or head.pdd_steps is not None or head.fused_pdd_heads is None
            or head.norm.weight.shape != (5376,) or head.norm.weight.dtype != torch.bfloat16
            or head.norm.weight.device.type != "npu" or not head.norm.weight.is_contiguous()):
        return None
    from ascendc_runtime import load
    lib = load()
    if not hasattr(lib, "queued_boundary_norm") or lib.aiv() <= 0:
        return None
    original = head.forward

    @wraps(original)
    def forward(x, *, t_emb, inverse_indices, pdd_step=None):
        if isinstance(x, FinalResidual):
            residual, gate, branch, idx = x
            if (len(t_emb) == 1 and len(inverse_indices) == len(residual)
                    and head.fused_pdd_heads is not None and pdd_step is not None):
                shift, scale = head.adaln_proj(t_emb)
                h = _boundary(lib, residual, head.norm, shift, scale, idx, gate, branch)
                video = head._fused_pdd_project(h, "video_out", pdd_step)
                return video, video.new_empty((len(video), 0))
            x = ops.indexed_gate(*x)
        return original(x, t_emb=t_emb, inverse_indices=inverse_indices, pdd_step=pdd_step)

    head.forward = forward
    return lib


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

    from tp_overlap import gate_enabled
    overlap = gate_enabled()
    side = torch.npu.Stream() if overlap else None

    boundary = _install_head(model, ops) if overlap else None
    half = None

    def wrap(block, last, index):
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

        @wraps(native)
        def streamed(x, *, t_emb, combined_indices, **attention):
            idx = combined_indices
            residual = x[0] if isinstance(x, tuple) else x
            if not enabled.get() or residual.dtype != torch.bfloat16 or not can_gate(residual):
                return run(x, t_emb=t_emb, combined_indices=idx, **attention)
            if isinstance(x, Prepared):
                x, h, params = x
            else:
                params = block.adaln_proj(t_emb)
                n = block.norm1
                args = (n.weight, *params[:2], idx, n.variance_epsilon)
                if isinstance(x, tuple):
                    x, h = gate_norm(*x, *args)
                elif (boundary is not None and idx.is_contiguous()
                      and gate_args(x, params[2], n, *params[:2], idx) is not None):
                    h = _boundary(boundary, x, n, *params[:2], idx)
                else:
                    h = ops.rms_norm_indexed_scale_shift(x, *args)
            _, _, gate, shift2, scale2, gate2 = params
            n = block.norm2
            kw = dict(attention, reference_kv_layer_index=block.layer_index)
            if getattr(block.attn, "vdn", None) is None:
                h = consume(block.attn, block.attn.out_proj,
                            lambda: gate_args(x, gate, n, shift2, scale2, idx), side, h,
                            post_cb=getattr(block.mlp, "_h3_strassen_prep", None), **kw)
            else:
                h = block.attn(h, **kw)
            if isinstance(h, tuple):
                x, h = h
            else:
                x, h = gate_norm(x, gate, h, n.weight, shift2, scale2, idx, n.variance_epsilon)
            if last:
                fc2 = getattr(block.mlp, "fc2", None)
                h = consume(block.mlp, fc2, None, side, h) if fc2 is not None else block.mlp(h)
                if (boundary is not None and len(t_emb) == 1 and idx.is_contiguous()
                        and attention.get("packed_total") == len(x)
                        and attention.get("reference_kv_state") is None
                        and gate_args(x, gate2, n, shift2, scale2, idx) is not None
                        and can_gate(h) and h.shape == x.shape):
                    return FinalResidual((x, gate2, h, idx))
                return ops.indexed_gate(x, gate2, h, idx)

            # Evaluate only after fc2 has passed the TP projection guards.
            following = model.blocks[index + 1]
            next_params = None

            def prepare():
                nonlocal next_params
                next_params = following.adaln_proj(t_emb)
                return gate_args(x, gate2, following.norm1, *next_params[:2], idx)

            h = consume(block.mlp, block.mlp.fc2, prepare, side, h,
                        post_cb=getattr(following.attn, "_h3_strassen_prep", None))
            if isinstance(h, tuple):
                return Prepared((*h, next_params))
            return x, gate2, h

        block.forward = streamed if overlap else run
        normal = block.forward

        @wraps(native)
        def dispatch(x, *, t_emb, combined_indices, **attention):
            nonlocal half
            if enabled.get() and os.getenv('H3_SP_HALF') == '1':
                from image_wave import _layout
                from sp_half import Half, State, eligible
                rows = len(combined_indices)
                spans = (_layout.get() or {}).get(rows)
                if isinstance(x, State) or (
                    index == 0 and eligible(spans, rows) and can_gate(x)
                    and attention.get('rope_table') is not None
                    and all(getattr(b.attn, 'vdn', None) is None for b in model.blocks)
                ):
                    if half is None:
                        from vllm.distributed import get_tp_group
                        half = Half(get_tp_group().device_group)
                        print(f'[H3] SP half rows={rows} requests={len(spans)}', flush=True)
                    return half.layer(block, x, t_emb, combined_indices, attention['rope_table'],
                                      spans, ops, gate_norm, last)
            return normal(x, t_emb=t_emb, combined_indices=combined_indices, **attention)

        block.forward = dispatch

    for i, block in enumerate(model.blocks):
        wrap(block, i == len(model.blocks) - 1, i)
    model.forward = transform
    print(f"[H3] chained gate + RMSNorm: {len(model.blocks)} blocks", flush=True)
