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


def _peer_ready(ctx):
    return ctx is not None and bool(ctx.loc_bufs) and all(ctx.used) and (ctx.ping & 1) == 0


@torch.no_grad()
def precapture_text_graphs(pipeline):
    """Prime the TP2 text buckets once, after DiT initializes both peer slots."""
    encoder = getattr(pipeline, "text_encoder", None)
    model = getattr(encoder, "text_model", None)
    ctx = getattr(pipeline, "_h3_peer_ctx", None)
    if (not getattr(model, "_h3_text_graph", False)
            or getattr(model, "_h3_text_precaptured", False)
            or os.getenv("H3_TEXT_GRAPH", "1") != "1"
            or os.getenv("H3_TEXT_PEER_HBM", "1") != "1"
            or getattr(pipeline, "text_encoder_tp_size", 1) != 2
            or getattr(pipeline, "_model_cpu_offload_modules", None)
            or not _peer_ready(ctx)
            or pipeline._uses_manual_component_offload(encoder)):
        return

    device = ctx.loc_bufs[0].device
    # Use the normal graph path and stream. Each layer consumes two peer slots.
    # Older graph installers advertised only the three-request buckets.
    buckets = getattr(model, "_h3_text_buckets", ((3, 128), (3, 256), (3, 384), (3, 512)))
    for batch, length in buckets:
        if batch * length * 5120 > ctx.loc_bufs[0].numel():
            continue
        embeds = torch.zeros((batch, length, 5120), dtype=torch.bfloat16, device=device)
        positions = torch.arange(length, device=device).view(1, 1, -1).expand(3, batch, -1)
        model(embeds, positions)
    model._h3_text_precaptured = True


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

    def graph_layer_ready(layer):
        for group, names in (("self_attn", ("qkv_proj", "o_proj")),
                             ("mlp", ("gate_up_proj", "down_proj"))):
            block = getattr(layer, group, None)
            for name in names:
                proj = getattr(block, name, None)
                weight = getattr(proj, "weight", None)
                if weight is None or weight.device.type != "npu" or getattr(proj, "bias", None) is not None:
                    return False
        return True

    if (os.getenv("H3_TEXT_GRAPH", "1") == "1" and hasattr(model, "rotary_emb")
            and len(layers) % 2 == 0 and int(os.getenv("H3_HOST_LAYERS", "0")) == 0
            and all(graph_layer_ready(layer) for layer in layers)):
        orig_model_fwd = model.forward
        inv_freq_cache = {}
        graph_cache = {}
        pool = None

        def _get_inv_freq(device):
            inv = inv_freq_cache.get(device)
            if inv is None:
                inv = model.rotary_emb._get_inv_freq(device)
                inv_freq_cache[device] = inv
            return inv

        @wraps(orig_model_fwd)
        def model_fwd(inputs_embeds, positions, *, visual_pos_masks=None,
                      deepstack_visual_embeds=None, rotary_inv_freq=None):
            nonlocal pool
            if (torch.is_grad_enabled() or visual_pos_masks is not None
                    or deepstack_visual_embeds is not None
                    or inputs_embeds.ndim != 3 or inputs_embeds.dtype != torch.bfloat16
                    or inputs_embeds.device.type != "npu"
                    or os.getenv("H3_TEXT_GRAPH", "1") != "1"
                    or os.getenv("H3_TEXT_PEER_HBM", "1") != "1"):
                return orig_model_fwd(
                    inputs_embeds, positions, visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    rotary_inv_freq=rotary_inv_freq,
                )
            ctx = getattr(owner(), "_h3_peer_ctx", None) if owner is not None else None
            bsz, seqlen, hdim = inputs_embeds.shape
            if (not _peer_ready(ctx)
                    or bsz not in (1, 2, 3) or not (1 <= seqlen <= 512) or hdim != 5120):
                inv = rotary_inv_freq if rotary_inv_freq is not None else _get_inv_freq(positions.device)
                return orig_model_fwd(
                    inputs_embeds, positions, visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    rotary_inv_freq=inv,
                )
            b_pad = 3 if bsz in (2, 3) else bsz
            s_pad = ((seqlen + 127) // 128) * 128
            if b_pad * s_pad * hdim > ctx.loc_bufs[0].numel():
                inv = rotary_inv_freq if rotary_inv_freq is not None else _get_inv_freq(positions.device)
                return orig_model_fwd(
                    inputs_embeds, positions, visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    rotary_inv_freq=inv,
                )
            if b_pad != bsz or s_pad != seqlen:
                h_in = inputs_embeds.new_zeros((b_pad, s_pad, hdim))
                h_in[:bsz, :seqlen].copy_(inputs_embeds)
                p_in = torch.arange(s_pad, device=positions.device, dtype=positions.dtype).view(1, 1, -1).expand(3, b_pad, -1).clone()
                p_in[:, :bsz, :seqlen].copy_(positions)
            else:
                h_in = inputs_embeds.contiguous()
                p_in = positions
            inv = rotary_inv_freq if rotary_inv_freq is not None else _get_inv_freq(p_in.device)
            cos, sin = model.rotary_emb(h_in, p_in, inv_freq=inv)
            cos = cos.contiguous()
            sin = sin.contiguous()
            stream_id = torch.npu.current_stream().npu_stream
            key = (inputs_embeds.device, stream_id, b_pad, s_pad)
            entry = graph_cache.get(key)
            if entry is None:
                st_h = torch.zeros_like(h_in)
                st_c = torch.zeros_like(cos)
                st_s = torch.zeros_like(sin)
                graph = torch.npu.NPUGraph()
                if pool is None:
                    pool = torch.npu.graph_pool_handle()
                # Serialized replays clone their output before another bucket runs.
                with torch.npu.graph(graph, pool=pool):
                    h = st_h
                    for dec in layers:
                        h = dec(h, position_embeddings=(st_c, st_s))
                    st_out = h
                entry = (graph, st_h, st_c, st_s, st_out)
                graph_cache[key] = entry
                print(f"[H3] Qwen3-VL NPUGraph captured shape=({b_pad}, {s_pad}) layers={len(layers)}", flush=True)
            else:
                graph, st_h, st_c, st_s, st_out = entry
            st_h.copy_(h_in)
            st_c.copy_(cos)
            st_s.copy_(sin)
            graph.replay()
            return st_out[:bsz, :seqlen].clone()

        model.forward = model_fwd
        model._h3_text_graph = True
        model._h3_text_buckets = ((3, 128), (3, 256), (3, 384), (3, 512), (1, 128), (1, 256))

    model._h3_text_fused = True
    print(f"[H3] text_fusion installed: attn={fused_attn} mlp={fused_mlp} (fused QKV + GateUp + npu_swiglu)", flush=True)
    return True
