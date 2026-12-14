"""Fused BF16 QKV & GateUp+SwiGLU for MiniMax-H3 Qwen3-VL text encoder on Ascend."""
from functools import wraps
import os

import torch
import torch.nn.functional as F


def _install_mlp_nz(mlp, npu):
    for proj, shape in ((mlp.gate_up_proj, (25600, 5120)), (mlp.down_proj, (5120, 12800))):
        weight = getattr(proj, "weight", None)
        if (weight is not None and weight.device.type == "npu" and weight.dtype == torch.bfloat16
                and tuple(weight.shape) == shape and npu.get_npu_format(weight) != 29):
            weight.data = npu.npu_format_cast(weight.data, 29)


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

    npu_rope = os.getenv("H3_TEXT_ROPE_NPU", "0") == "1"
    fused_attn = 0
    fused_mlp = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "qkv_proj") and not is_quant(attn.qkv_proj):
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
                if npu_rope:
                    cos, sin = cos[:, None], sin[:, None]
                    query_states = torch_npu.npu_rotary_mul(query_states, cos, sin)
                    key_states = torch_npu.npu_rotary_mul(key_states, cos, sin)
                else:
                    query_states, key_states = apply_rope(query_states, key_states, cos, sin)
                attn_output = sdpa(query_states, key_states, value_states)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return _self.o_proj(attn_output)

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
                return _self.down_proj(act)

            mlp.forward = mlp_fwd
            fused_mlp += 1

    model._h3_text_fused = True
    print(f"[H3] text_fusion installed: attn={fused_attn} mlp={fused_mlp} (fused QKV + GateUp + npu_swiglu)", flush=True)
    return True
