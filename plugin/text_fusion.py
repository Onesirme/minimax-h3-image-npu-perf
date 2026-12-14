"""Fused BF16 QKV & GateUp+SwiGLU for MiniMax-H3 Qwen3-VL text encoder on Ascend."""
from functools import wraps
import os
import weakref

import torch
import torch.nn.functional as F


def _install_mlp_nz(mlp, npu):
    for proj, shape in ((mlp.gate_up_proj, (25600, 5120)), (mlp.down_proj, (5120, 12800))):
        weight = getattr(proj, "weight", None)
        if (weight is not None and weight.device.type == "npu" and weight.dtype == torch.bfloat16
                and tuple(weight.shape) == shape and npu.get_npu_format(weight) != 29):
            weight.data = npu.npu_format_cast(weight.data, 29)


def _install_attn_nz(attn, npu):
    for proj, shape in ((attn.qkv_proj, (5120, 5120)), (attn.o_proj, (5120, 4096))):
        weight = getattr(proj, "weight", None)
        if (weight is not None and weight.device.type == "npu" and weight.dtype == torch.bfloat16
                and tuple(weight.shape) == shape and npu.get_npu_format(weight) != 29):
            weight.data = npu.npu_format_cast(weight.data, 29)


def _row_projection(proj, x, owner):
    # DiT attaches its context lazily after warmup. Never hold it past teardown.
    ctx = getattr(owner(), "_h3_peer_ctx", None) if owner is not None else None
    if (os.getenv("H3_TEXT_PEER_HBM", "1") != "1" or getattr(proj, "bias", None) is not None
            or ctx is None or not ctx.loc_bufs or getattr(proj, "_tp_size", 1) != 2
            or not proj.input_is_parallel or proj.output_dtype != torch.bfloat16
            or x.dtype != torch.bfloat16 or x.device.type != "npu" or not x.is_contiguous()
            or proj.weight.dtype != x.dtype or proj.weight.shape != (5120, x.shape[-1])
            or not hasattr(ctx.lib, "queued_peer_add_bf16")):
        return proj(x)
    slot = ctx.ping & 1
    buf = ctx.loc_bufs[slot]
    rows = x.numel() // x.shape[-1]
    numel = rows * 5120
    if not rows or numel > buf.numel() or buf.device != x.device:
        return proj(x)
    local = buf.view(-1)[:numel].view(rows, 5120)
    out = x.new_empty((*x.shape[:-1], 5120))
    lib = ctx.lib
    # Same protocol as project_gated_peer. The other rank records our my_done
    # after its last read. Consume that notification before overwriting the slot.
    if ctx.used[slot]:
        lib.queued_wait_notify(ctx.my_done[slot])
    torch.mm(x.view(rows, -1), proj.weight.t(), out=local)
    lib.queued_record_notify(ctx.peer_ready[slot][0])
    lib.queued_wait_notify(ctx.my_ready[slot][0])
    lib.queued_peer_add_bf16(ctx.full_aiv, (local, out), ctx.peer_ptrs[slot], numel)
    lib.queued_record_notify(ctx.peer_done[slot])
    ctx.used[slot] = True
    ctx.ping += 1
    return out


def install_text_fusion(pipeline):
    if os.getenv("H3_TEXT_FUSION", "0") != "1":
        return False
    encoder = getattr(pipeline, "text_encoder", None)
    model = getattr(encoder, "text_model", None)
    if model is None or getattr(model, "_h3_text_fused", False):
        return False
    layers = getattr(model, "layers", None)
    if not layers:
        return False

    from vllm_omni.diffusion.models.minimax_h3 import encoder as enc_mod
    is_quant = enc_mod._is_quantized_linear
    apply_rope = enc_mod._apply_rotary_pos_emb
    sdpa = enc_mod._scaled_dot_product_attention
    import torch_npu

    owner = weakref.ref(pipeline) if getattr(pipeline, "text_encoder_tp_size", 1) == 2 else None
    fused_attn = 0
    fused_mlp = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "qkv_proj") and not is_quant(attn.qkv_proj):
            if os.getenv("H3_TEXT_ATTN_NZ", "1") == "1":
                _install_attn_nz(attn, torch_npu)
            orig_attn = attn.forward

            @wraps(orig_attn)
            def attn_fwd(hidden_states, position_embeddings, _self=attn, _orig=orig_attn):
                if torch.is_grad_enabled() or hidden_states.device.type != "npu":
                    return _orig(hidden_states, position_embeddings=position_embeddings)
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, _self.head_dim)
                q_local = _self.qkv_proj.local_num_heads * _self.head_dim
                kv_local = _self.qkv_proj.local_num_kv_heads * _self.head_dim
                qkv = F.linear(hidden_states, _self.qkv_proj.weight)
                query, key, value = qkv.split((q_local, kv_local, kv_local), dim=-1)
                query_states = _self.q_norm(query.view(hidden_shape)).transpose(1, 2)
                key_states = _self.k_norm(key.view(hidden_shape)).transpose(1, 2)
                value_states = value.view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                query_states, key_states = apply_rope(query_states, key_states, cos, sin)
                attn_output = sdpa(query_states, key_states, value_states)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return _row_projection(_self.o_proj, attn_output, owner)

            attn.forward = attn_fwd
            fused_attn += 1

        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate_up_proj") and not is_quant(mlp.gate_up_proj):
            _install_mlp_nz(mlp, torch_npu)
            orig_mlp = mlp.forward

            @wraps(orig_mlp)
            def mlp_fwd(x, _self=mlp, _orig=orig_mlp):
                if torch.is_grad_enabled() or x.device.type != "npu":
                    return _orig(x)
                gu = F.linear(x, _self.gate_up_proj.weight)
                act = torch_npu.npu_swiglu(gu, -1)
                return _row_projection(_self.down_proj, act, owner)

            mlp.forward = mlp_fwd
            fused_mlp += 1

    model._h3_text_fused = True
    print(f"[H3] text_fusion installed: attn={fused_attn} mlp={fused_mlp} (fused QKV + GateUp + npu_swiglu)", flush=True)
    return True
