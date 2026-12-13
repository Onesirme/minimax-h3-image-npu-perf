"""Independent T2I requests share only dense projections and TP collectives."""
from contextvars import ContextVar
from functools import wraps
import os
import time

import torch

from dual_die import TilesSent, ensure_layout, wave_p2p

_layout = ContextVar("h3_wave_layout", default=None)


def isolated_attention(native):
    """Never ask the single-document NPU prefix kernel to mask another image."""
    @wraps(native)
    def split(self, q, k, v, **kw):
        if kw.get("num_requests", 1) == 1:
            return native(self, q, k, v, **kw)
        plans = _layout.get()
        if plans is None or q.shape[0] not in plans or not q.shape == k.shape == v.shape:
            raise ValueError("no matching TP2 document plan")
        parts = []
        from dit_io import _pack_scope
        scope = _pack_scope.get()
        spans = plans[q.shape[0]]
        if len(spans) != kw["num_requests"] or kw.get("packed_total", len(q)) != len(q):
            raise ValueError("inconsistent TP2 document count or length")
        for i, (start, end, used, cu) in enumerate(spans):
            token = _pack_scope.set(scope.children[i] if scope and scope.children else None)
            try:
                parts.append(native(self, q[start:end], k[start:end], v[start:end],
                                    packed_total=end-start, cu_seqlens=cu, max_seqlen=used))
            finally:
                _pack_scope.reset(token)
        return torch.cat(parts, dim=0)
    return split


def documents(branches, device):
    plans = {}
    for text in (True, False):
        spans = []
        offset = 0
        for b in branches:
            total = b.text_len if text else b.seq_len
            used = b.text_len if text else b.used_len
            bounds = [0, used] if total == used else [0, used, total]
            spans.append((offset, offset + total, used,
                          torch.tensor(bounds, device=device, dtype=torch.int32)))
            offset += total
        plans[offset] = spans
    return plans


def text_pair(pipeline, parsed, image):
    """One host->device copy per layer; attention remains causal per batch row."""
    from text_fusion import install_text_fusion
    install_text_fusion(pipeline)
    encoder = pipeline.text_encoder
    if (os.getenv("H3_PAIR_TEXT", "1") == "0" or getattr(pipeline, "_h3_pair_text_disabled", False)
            or pipeline.text_encoder_tp_size != 2
            or getattr(pipeline, "_model_cpu_offload_modules", None)
            or pipeline._uses_manual_component_offload(encoder)):
        return [pipeline._encode_text(p["prompt"], []) for p in parsed]
    presentations = [image.minimax_h3_image_presentation(
        pipeline.tokenizer, prompt=p["prompt"], image_token_counts=[]) for p in parsed]
    ids = torch.nn.utils.rnn.pad_sequence([x[0] for x in presentations], batch_first=True)
    if any((ids == tok).any().item() for tok in (encoder.image_token_id, encoder.video_token_id)):
        return [pipeline._encode_text(p["prompt"], []) for p in parsed]
    encoder.load_to_device()
    model = encoder.text_model
    ids = ids.to(pipeline.device, torch.long)
    # The three position axes coincide for text. Only right padding is added,
    # so no original token can attend to it. All rows use all encoder layers.
    pos = torch.arange(ids.shape[1], device=ids.device).view(1, 1, -1).expand(3, len(parsed), -1)
    states = model(model.embed_tokens(ids), pos).to(torch.bfloat16)
    states = image._broadcast_tensor(states, dtype=torch.bfloat16, device=pipeline.device)
    print(f"[H3] shared encoder batch={tuple(ids.shape)}", flush=True)
    result = [(states[i, :length], tags) for i, (_, tags, length) in enumerate(presentations)]
    if os.getenv("H3_CHECK_TEXT") == "1" and not getattr(pipeline, "_h3_checked_text", False):
        refs = []
        ok = True
        for idx, ((state, tags), item) in enumerate(zip(result, parsed)):
            ref, rtags = pipeline._encode_text(item['prompt'], [])
            refs.append((ref, rtags))
            s = state.to(torch.bfloat16)
            r = ref.to(state.device, torch.bfloat16)
            sf, rf = s.float(), r.float()
            ref_max = rf.abs().max().item()
            diff = (sf - rf).abs().max().item()
            cos = torch.nn.functional.cosine_similarity(sf.reshape(-1), rf.reshape(-1), dim=0).item()
            rel_l2 = (sf - rf).norm().item() / max(rf.norm().item(), 1e-12)
            su = s.contiguous().view(torch.int16).to(torch.int32)
            ru = r.contiguous().view(torch.int16).to(torch.int32)
            so = torch.where(su < 0, -32768 - su, su)
            ro = torch.where(ru < 0, -32768 - ru, ru)
            sig = rf.abs() > 1e-4
            max_ulp = int((so - ro).abs()[sig].max().item()) if sig.any() else 0
            print(f"[H3] text_parity idx={idx} len={state.shape[0]} ref_abs_max={ref_max:.2f} "
                  f"max_abs_diff={diff:.4f} cos={cos:.8f} rel_l2={rel_l2:.6e} max_ulp_sig={max_ulp}", flush=True)
            if cos < 0.9999 or max_ulp > 4:
                ok = False
        pipeline._h3_checked_text = True
        if not ok:
            pipeline._h3_pair_text_disabled = True
            print("[H3] text_pair REJECTED -> fallback serial _encode_text", flush=True)
            return refs
    return result


_PACKED_CACHE = {}


def _get_packed(image, length, h, w):
    key = (length, h, w)
    cached = _PACKED_CACHE.get(key)
    if cached is None:
        cached = image.minimax_h3_packed_sequence_ref2va_blocks(
            text_len=length, latent_t=1, latent_h=h, latent_w=w, audio_t=0, ref_blocks=[],
            seq_len=image._image_packed_seq_len(length + h * w // 4))
        _PACKED_CACHE[key] = cached
    return cached


def encode(pipeline, parsed, image, text, noise_npu=None):
    w, h = parsed["canvas"]
    h, w = h // 16, w // 16
    if noise_npu is None:
        rng = torch.Generator(device=parsed["generator_device"]).manual_seed(parsed["seed"])
        noise_npu = pipeline._noise_rows(rng, h, w).to(device=pipeline.device, dtype=torch.float32)
    hidden, tags = text
    length = hidden.shape[0]
    packed = _get_packed(image, length, h, w)
    tokens = packed["token_tags"].clone()
    tokens[packed["text_pos"].view(-1)] = tags
    branch = image.MiniMaxH3DenoiseBranch(packed=packed, text_embeddings=hidden,
                                         token_tags=tokens, device=pipeline.device)
    return branch, noise_npu


def _batch_noise_tp2(pipeline, parsed, image):
    import torch.distributed as dist
    if not dist.is_initialized() or not hasattr(pipeline, "_dit_rank"):
        return [None] * len(parsed)
    try:
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        group = tp.device_group
        if dist.get_world_size(group) != 2:
            return [None] * len(parsed)
        src_global = dist.get_global_rank(group, 0)
    except Exception:
        return [None] * len(parsed)
    w0, h0 = parsed[0]["canvas"]
    lh, lw = h0 // 16, w0 // 16
    seq_rows = (lh * lw) // 4
    row_width = image._LATENT_CHANNELS * 4
    if pipeline._dit_rank == 0:
        noises = []
        for p in parsed:
            rng = torch.Generator(device=p["generator_device"]).manual_seed(p["seed"])
            noises.append(pipeline._noise_rows(rng, lh, lw))
        buf = torch.stack(noises, dim=0).to(device=pipeline.device, dtype=torch.float32)
    else:
        buf = torch.empty((len(parsed), seq_rows, row_width), device=pipeline.device, dtype=torch.float32)
    dist.broadcast(buf, src=src_global, group=group)
    return [buf[i].contiguous() for i in range(len(parsed))]


def denoise_pair(pipeline, parsed, image):
    from vllm_omni.diffusion.models.minimax_h3.batched_packing import minimax_h3_batched_forward_kwargs
    device = pipeline.device
    from tp_overlap import mem_probe
    _st = os.getenv("H3_STAGE_TIME") == "1" and pipeline._dit_rank == 0
    _t0 = time.perf_counter() if _st else 0.0
    texts = text_pair(pipeline, parsed, image)
    if _st: torch.npu.synchronize()
    _t1 = time.perf_counter() if _st else 0.0
    mem_probe(pipeline._dit_rank, "text_encode_wave")
    noises = _batch_noise_tp2(pipeline, parsed, image)
    branches, rows = zip(*(encode(pipeline, p, image, text, n) for p, text, n in zip(parsed, texts, noises)))
    if _st: torch.npu.synchronize()
    _t2 = time.perf_counter() if _st else 0.0
    sigmas = image.minimax_h3_image_run_sigmas(pipeline.pdd_sigmas)
    grid = torch.tensor(sigmas, device=device, dtype=torch.float32)
    delta = grid[:-1] - grid[1:]
    audio = torch.empty((0, image.MINIMAX_H3_AUDIO_ROW_WIDTH), device=device, dtype=torch.float32)
    batch = len(parsed)
    steps = parsed[0]["steps"]
    marker = _layout.set(documents(branches, device))
    try:
        with pipeline._resident_dit_layers_on_device(), pipeline.progress_bar(total=steps) as bar:
            if os.environ.get("H3_NZ") == "1":
                ensure_layout(pipeline)
            for step in range(steps):
                image.check_request_cancellation()
                t = [1.0 - sigmas[step]] * batch
                args = minimax_h3_batched_forward_kwargs(
                    branches=branches, video_rows=rows, audio_rows=[audio] * batch,
                    t_video=t, t_audio=t, imgvid_cond_timesteps=[image.MINIMAX_H3_IMGVID_COND_TIMESTEP] * batch,
                    audio_ref_cond_timesteps=[1.0] * batch)
                args["skip_mask_out_condition"] = True
                velocity, _ = pipeline.transformer(pdd_step=step, **args)
                for target, update in zip(rows, velocity.split([r.shape[0] for r in rows])):
                    image._euler_target_step(target, update, 0, delta[step])
                bar.update()
    finally:
        _layout.reset(marker)
    table = getattr(pipeline, "_h3_table", None)
    if table is not None:
        table.finish()
    if _st:
        torch.npu.synchronize()
        _t3 = time.perf_counter()
        print(f"[H3] stage_time B={batch} text={(_t1-_t0)*1000:.1f}ms enc={(_t2-_t1)*1000:.1f}ms dit={(_t3-_t2)*1000:.1f}ms", flush=True)
    return rows


def decode(pipeline, rows, p, image):
    image.check_request_cancellation()
    w, h = p["canvas"]
    latent = image.minimax_h3_unpatchify_video_tokens(
        rows.float(), latent_shape=(1, h//32, w//32, image._LATENT_CHANNELS), patch_size=image._PATCH)
    try:
        x = pipeline.vae.decode_latent(latent, group=pipeline._vae_group, use_cuda_graph=pipeline._vae_cuda_graph)
    except TilesSent:
        return None
    x = image.minimax_h3_quantize_image(x)  # Original final RGB -> uint8 PNG conversion.
    if (w, h) != (p["width"], p["height"]):
        x = image.minimax_h3_resize_image_output(x, p["width"], p["height"])
    rgb = x.permute(0, 2, 3, 1).contiguous()
    if wave_p2p.get():
        return torch.empty_like(rgb,device='cpu',pin_memory=True).copy_(rgb,non_blocking=True)
    return rgb.cpu()


def maybe_trim_reserved():
    if torch.npu.memory_reserved() > 52 * 1024**3:
        torch.npu.empty_cache()


def register_pair():
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as image
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention
    cls = image.MiniMaxH3ImagePipeline
    original = cls.forward
    if getattr(original, "_h3_pair", False):
        return

    from tp_overlap import mem_probe
    original_encode = cls._encode_text

    @wraps(original_encode)
    def encode_text(self, *args, **kwargs):
        from text_fusion import install_text_fusion
        install_text_fusion(self)
        mem_probe(self._dit_rank, "before_text_encode")
        result = original_encode(self, *args, **kwargs)
        mem_probe(self._dit_rank, "text_encode")
        return result

    cls._encode_text = encode_text

    @wraps(original)
    @torch.no_grad()
    def forward(self, request):
        if not getattr(self, "_h3_trimmed_start", False):
            maybe_trim_reserved()
            self._h3_trimmed_start = True
        if request.num_reqs == 1:
            result = original(self, request)
            maybe_trim_reserved()
            return result
        singles = [type(request)(requests=[req]) for req in request.requests]
        parsed = [self._parse_request(single) for single in singles]
        if (not 2 <= len(parsed) <= int(os.environ["H3_WAVE"]) or any(p["references"] or p["output_type"] == "latent" for p in parsed)
                or any(parsed[0][k] != p[k] for p in parsed[1:] for k in ("width", "height", "steps", "canvas"))):
            return [original(self, s) for s in singles]
        print(f"[H3] paired DiT: requests={len(parsed)} steps={parsed[0]['steps']} canvas={parsed[0]['canvas']}", flush=True)
        rows = denoise_pair(self, parsed, image)
        _stv = os.getenv("H3_STAGE_TIME") == "1" and self._dit_rank == 0
        _tv0 = time.perf_counter() if _stv else 0.0
        token = wave_p2p.set(os.getenv('H3_VAE_P2P','1') == '1')
        try:
            outputs = [image.DiffusionOutput(output=decode(self,r,p,image)) for r,p in zip(rows,parsed)]
            if wave_p2p.get() and self._dit_rank == 0:
                torch.npu.current_stream().synchronize()
        finally:
            wave_p2p.reset(token)
        if _stv:
            print(f"[H3] stage_time B={len(parsed)} vae_d2h={(time.perf_counter()-_tv0)*1000:.1f}ms", flush=True)

        return outputs

    forward._h3_pair = True
    cls.forward = forward
    cls.supports_request_batch = True
    MiniMaxH3Attention._run_packed_attention = isolated_attention(MiniMaxH3Attention._run_packed_attention)
