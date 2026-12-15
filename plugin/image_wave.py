"""Independent T2I requests share only dense projections and TP collectives."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import wraps
import os
import time
import weakref

import torch
import torch.distributed as dist

from step_fast import finish_wave
from dual_die import StitchedRGB, TilesSent, ensure_layout, post_owner, wave_p2p
from vae_split import local_owner, local_tiles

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


def _cpu_noise(p, slot):
    rng = torch.Generator(device="cpu").manual_seed(p["seed"])
    torch.randn(slot.shape, generator=rng, out=slot)


_noise_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-noise")


def _noise_shape(pipeline, parsed, image):
    """Only the same-canvas, reference-free CPU RNG path can share this draw."""
    if os.getenv("H3_WAVE_NOISE", "1") != "1":
        return None
    group = getattr(pipeline, "_vae_group", None)
    if (len(parsed) < 2 or group is None or dist.get_world_size(group) != 2
            or any(p["generator_device"] != "cpu" for p in parsed)):
        return None
    w, h = (d // 16 for d in parsed[0]["canvas"])
    pt, ph, pw = image._PATCH
    if pt != 1 or h % ph or w % pw:
        return None
    return (len(parsed), image._LATENT_CHANNELS, 1, h, w)


def _noise_buffer(pipeline, shape):
    return torch.empty(shape, device="cpu", dtype=torch.float32,
                       pin_memory=torch.device(pipeline.device).type != "cpu")


def _fill_noise(parsed, buf):
    for p, slot in zip(parsed, buf.split(1)):
        _cpu_noise(p, slot)
    return buf


def _start_noise(pipeline, parsed, image):
    if os.getenv("H3_ASYNC_RANDN", "1") != "1":
        return None
    shape = _noise_shape(pipeline, parsed, image)
    if shape is None or dist.get_rank(pipeline._vae_group) != 0:
        return None
    # Each future owns its storage. Allocate pinned memory on the device thread.
    with torch.inference_mode(False):
        buf = _noise_buffer(pipeline, shape)
    return _noise_pool.submit(_fill_noise, parsed, buf)


def _wave_noise(pipeline, parsed, image, future=None):
    shape = _noise_shape(pipeline, parsed, image)
    if shape is None:
        return None
    group = pipeline._vae_group
    h, w = shape[-2:]
    pt, ph, pw = image._PATCH
    with torch.inference_mode(False):
        if dist.get_rank(group) == 0:
            if future is not None:
                buf = future.result()
            else:
                buf = getattr(pipeline, "_h3_noise_buffer", None)
                if buf is None or buf.shape != shape:
                    buf = pipeline._h3_noise_buffer = _noise_buffer(pipeline, shape)
                _fill_noise(parsed, buf)
            raw = buf.to(pipeline.device, non_blocking=True)
            noise = image.minimax_h3_patchify_video_latent(raw, patch_size=list(image._PATCH))
        else:
            noise = torch.empty((len(parsed) * (h // ph) * (w // pw),
                                 image._LATENT_CHANNELS * pt * ph * pw),
                                device=pipeline.device, dtype=torch.float32)
        work = dist.broadcast(noise, src=dist.get_global_rank(group, 0), group=group, async_op=True)
    return noise, work


def _noise_parts(pending, batch):
    if pending is None:
        return [None] * batch
    noise, work = pending
    work.wait()
    return noise.chunk(batch)


def _wave_kwargs(build, branches, rows, audio, image, timestep):
    batch = len(branches)
    t = [timestep] * batch
    args = build(branches=branches, video_rows=rows, audio_rows=[audio] * batch,
                 t_video=t, t_audio=t, imgvid_cond_timesteps=[image.MINIMAX_H3_IMGVID_COND_TIMESTEP] * batch,
                 audio_ref_cond_timesteps=[1.0] * batch)
    args["skip_mask_out_condition"] = True
    return args


def _update_wave_kwargs(args, rows, timestep):
    # Pure T2I waves have one shared timestep, including text and padding.
    args["unique_timesteps"].fill_(timestep)
    args["x"][0].index_copy_(0, args["img_pos_info"]["position_ids"], torch.cat(rows))


def denoise_pair(pipeline, parsed, image):
    from vllm_omni.diffusion.models.minimax_h3.batched_packing import minimax_h3_batched_forward_kwargs
    device = pipeline.device
    from tp_overlap import mem_probe
    _st = os.getenv("H3_STAGE_TIME") == "1" and pipeline._dit_rank == 0
    _t0 = time.perf_counter() if _st else 0.0
    future = _start_noise(pipeline, parsed, image)
    try:
        texts = text_pair(pipeline, parsed, image)
    except BaseException:
        if future is not None:
            future.cancel()
        raise
    pending = _wave_noise(pipeline, parsed, image, future)
    if future is not None:
        print(f"[H3] async CPU noise batch={len(parsed)}", flush=True)
    del future
    if _st: torch.npu.synchronize()
    _t1 = time.perf_counter() if _st else 0.0
    mem_probe(pipeline._dit_rank, "text_encode_wave")
    noise = _noise_parts(pending, len(parsed))
    branches, rows = zip(*(encode(pipeline, p, image, text, r) for p, text, r in zip(parsed, texts, noise)))
    del pending, noise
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
            table = getattr(pipeline, "_h3_table", None)
            args = _wave_kwargs(minimax_h3_batched_forward_kwargs, branches, rows, audio, image, 1.0 - sigmas[0])
            for step in range(steps):
                image.check_request_cancellation()
                t_val = 1.0 - sigmas[step]
                if step:
                    _update_wave_kwargs(args, rows, t_val)
                if table is not None and hasattr(table, "set_step_hint"):
                    table.set_step_hint((round(float(t_val), 7),))
                try:
                    velocity, _ = pipeline.transformer(pdd_step=step, **args)
                finally:
                    if table is not None and hasattr(table, "set_step_hint"):
                        table.set_step_hint(None)
                for target, update in zip(rows, velocity.split([r.shape[0] for r in rows])):
                    image._euler_target_step(target, update, 0, delta[step])
                bar.update()
    finally:
        _layout.reset(marker)
        finish_wave(pipeline)
    if _st:
        torch.npu.synchronize()
        _t3 = time.perf_counter()
        print(f"[H3] stage_time B={batch} text={(_t1-_t0)*1000:.1f}ms enc={(_t2-_t1)*1000:.1f}ms dit={(_t3-_t2)*1000:.1f}ms", flush=True)
    return rows


_PINNED_RGB_POOL = [None] * 3


def _pinned_rgb(shape, slot):
    # A wave uses a different slot for each image. Keep an outstanding
    # worker output alive on its own storage if IPC still holds the view.
    entry = _PINNED_RGB_POOL[slot] if slot < len(_PINNED_RGB_POOL) else None
    if entry is None or entry[0].shape != shape or entry[1]() is not None:
        target = torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)
        if not target.is_pinned():
            raise RuntimeError("RGB D2H destination is not pinned")
        if entry is None and slot < len(_PINNED_RGB_POOL):
            print(f"[H3] RGB D2H slot={slot} pinned=True", flush=True)
    else:
        target = entry[0]
    view = target.view_as(target)
    if slot < len(_PINNED_RGB_POOL):
        _PINNED_RGB_POOL[slot] = target, weakref.ref(view)
    return view


def _latent(rows, p, image):
    image.check_request_cancellation()
    w, h = p["canvas"]
    return image.minimax_h3_unpatchify_video_tokens(
        rows.float(), latent_shape=(1, h//32, w//32, image._LATENT_CHANNELS), patch_size=image._PATCH)


def decode(pipeline, rows, p, image, slot=0, side=None, held=None):
    latent = _latent(rows, p, image)
    fast = (tuple(p["canvas"]) == (4096, 4096) == (p["width"], p["height"])
            and os.getenv("H3_VAE_POST", "1") == "1")
    token = post_owner.set(pipeline.vae if fast else None)
    copy = _copy_rgb
    try:
        x = pipeline.vae.decode_latent(latent, group=pipeline._vae_group, use_cuda_graph=pipeline._vae_cuda_graph)
    except StitchedRGB as done:
        x, = done.args
        copy = _copy_hwc
    except TilesSent:
        return None
    finally:
        post_owner.reset(token)
    if side is None:
        return copy(x, p, image, slot)
    held.append(x)
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        return copy(x, p, image, slot)


def _rgb(x, p, image):
    w, h = p["canvas"]
    x = image.minimax_h3_quantize_image(x)  # Original final RGB -> uint8 PNG conversion.
    if (w, h) != (p["width"], p["height"]):
        x = image.minimax_h3_resize_image_output(x, p["width"], p["height"])
    return x.permute(0, 2, 3, 1).contiguous()


def _copy_rgb(x, p, image, slot):
    return _copy_hwc(_rgb(x, p, image), p, image, slot)


def _copy_hwc(rgb, p, image, slot):
    if wave_p2p.get():
        return _pinned_rgb(rgb.shape, slot).copy_(rgb, non_blocking=True)
    return rgb.cpu()


def _parallel_images(pipeline, parsed):
    group = getattr(pipeline, "_vae_group", None)
    return (wave_p2p.get() and os.getenv("H3_VAE_IMG_PAR", "1") == "1"
            and len(parsed) in (2, 3) and group is not None
            and os.getenv("H3_TILE_CHUNK", "32") == "32"
            and os.getenv("H3_TILE_BATCH", "8") == "8"
            and all(tuple(p["canvas"]) == (4096, 4096) for p in parsed)
            and dist.is_initialized() and dist.get_world_size(group) == 2
            and dist.get_rank(group) == pipeline._dit_rank)


def _decode_parallel(pipeline, rows, parsed, image):
    rank, group = pipeline._dit_rank, pipeline._vae_group
    p = parsed[rank]
    latent = _latent(rows[rank], p, image)
    token = local_owner.set(pipeline.vae)
    try:
        x = pipeline.vae.decode_latent(latent, group=None, use_cuda_graph=False)
    finally:
        local_owner.reset(token)
    rgb = _rgb(x, p, image)
    del x
    result = [None] * len(parsed)
    peer = dist.get_global_rank(group, 1 - rank)
    if rank == 1:
        dist.isend(rgb, dst=peer, group=group).wait()
    else:
        with torch.inference_mode(False):
            recv = torch.empty_like(rgb)
        work = dist.irecv(recv, src=peer, group=group)
        try:
            result[0] = _pinned_rgb(rgb.shape, 0).copy_(rgb, non_blocking=True)
        finally:
            work.wait()
        result[1] = _pinned_rgb(recv.shape, 1).copy_(recv, non_blocking=True)
    if len(parsed) == 3:
        result[2] = decode(pipeline, rows[2], parsed[2], image, 2)
    return [image.DiffusionOutput(output=x) for x in result]


def _decode_wave(pipeline, rows, parsed, image):
    pinned = wave_p2p.get() and pipeline._dit_rank == 0
    side = None
    if _parallel_images(pipeline, parsed):
        try:
            return _decode_parallel(pipeline, rows, parsed, image)
        finally:
            torch.npu.current_stream().synchronize()
    if pinned and len(parsed) == 3:
        side = getattr(pipeline, "_h3_rgb_stream", None)
        if side is None:
            side = pipeline._h3_rgb_stream = torch.npu.Stream()
    # Retain main-stream pixel storage until the last side-stream DMA completes.
    held = []
    try:
        return [image.DiffusionOutput(output=decode(pipeline, r, p, image, i, side, held))
                for i, (r, p) in enumerate(zip(rows, parsed))]
    finally:
        if pinned:
            main = torch.npu.current_stream()
            if side is not None:
                main.wait_stream(side)
            main.synchronize()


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

    from vllm_omni.diffusion.models.minimax_h3 import image_vae
    if hasattr(image_vae, "_run_tiles"):
        image_vae._run_tiles = local_tiles(image_vae)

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
            outputs = _decode_wave(self, rows, parsed, image)
        finally:
            wave_p2p.reset(token)
        if _stv:
            print(f"[H3] stage_time B={len(parsed)} vae_d2h={(time.perf_counter()-_tv0)*1000:.1f}ms", flush=True)

        return outputs

    forward._h3_pair = True
    cls.forward = forward
    cls.supports_request_batch = True
    MiniMaxH3Attention._run_packed_attention = isolated_attention(MiniMaxH3Attention._run_packed_attention)
