"""Instance-local MiniMax H3 ViT decoder fusion for BF16 inference on Ascend."""
import os
from contextvars import ContextVar
from functools import cache, wraps

import torch
import torch.nn.functional as F

# Also used by the separate split-linear plugin when both paths are installed.
EXACT_FULL32_SUFFIXES = ("x_embedder", "ff.w1", "proj_out")
_BATCHES = (32,)
_FULL_BATCHES = (8, 28, 29, 32)
_EPS = 1e-5
# Pass the next norm only within a single full-batch decoder invocation.
_next_norm = ContextVar("vae_next_norm", default=None)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _vae_rms_norm(X, W, Y, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
                      ROWS: tl.constexpr, AFFINE: tl.constexpr, EPSILON: tl.constexpr):
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        c = tl.arange(0, WIDTH)
        x = tl.load(X + r[:, None] * STRIDE + c[None, :]).to(tl.float32)
        variance = tl.sum(x * x, axis=1) / WIDTH
        y = x * tl.rsqrt(variance + EPSILON)[:, None]
        if AFFINE:
            w = tl.load(W + c).to(tl.float32)
            y = y * w[None, :]
        tl.store(Y + r[:, None] * WIDTH + c[None, :], y.to(tl.bfloat16))


    @triton.jit
    def _norm_rotate(X, Y, token, c, s, S: tl.constexpr, EPSILON: tl.constexpr):
        # One token, 16 heads. X is a view of interleaved QKV, Y is dense BNSD.
        heads = tl.arange(0, 16)
        src = (token * 16 + heads) * 192
        dst = ((token // S * 16 + heads) * S + token % S) * 64
        lanes = tl.arange(0, 64)
        x = tl.load(X + src[:, None] + lanes[None, :]).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=1) / 64 + EPSILON)
        rot = tl.arange(0, 16)
        idx = src[:, None] + rot[None, :]
        a = tl.load(X + idx).to(tl.float32)
        b = tl.load(X + idx + 16).to(tl.float32)
        # Preserve the BF16 output of _fp32_norm and both BF16 RoPE products.
        a = (a * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        b = (b * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        ac = (a * c[None, :]).to(tl.bfloat16).to(tl.float32)
        bs = (b * s[None, :]).to(tl.bfloat16).to(tl.float32)
        bc = (b * c[None, :]).to(tl.bfloat16).to(tl.float32)
        a_sin = (a * s[None, :]).to(tl.bfloat16).to(tl.float32)
        out = dst[:, None] + rot[None, :]
        tl.store(Y + out, (ac - bs).to(tl.bfloat16))
        tl.store(Y + out + 16, (bc + a_sin).to(tl.bfloat16))
        tail = 32 + tl.arange(0, 32)
        z = tl.load(X + src[:, None] + tail[None, :]).to(tl.float32)
        tl.store(Y + dst[:, None] + tail[None, :], (z * inv[:, None]).to(tl.bfloat16))


    @triton.jit
    def _qk_bnsd(Q, K, Cos, Sin, OQ, OK, S: tl.constexpr, EPSILON: tl.constexpr):
        token = tl.program_id(0)
        idx = token % S * 32 + tl.arange(0, 16)
        c = tl.load(Cos + idx).to(tl.float32)
        s = tl.load(Sin + idx).to(tl.float32)
        _norm_rotate(Q, OQ, token, c, s, S, EPSILON)
        _norm_rotate(K, OK, token, c, s, S, EPSILON)


def _rms(x, weight):
    if weight.dtype == torch.bfloat16:
        import torch_npu
        return torch_npu.npu_rms_norm(x, weight, epsilon=_EPS)[0]
    # The 29 x 261 tail has an odd number of rows. Never read past its end.
    tokens = x.shape[0] * x.shape[1]
    rows = 4 if tokens % 4 == 0 else 1
    y = torch.empty_like(x)
    _vae_rms_norm[(tokens // rows,)](x, weight, y, 1024, 1024, rows, True, _EPS)
    return y


def _split8(linear, x):
    if x.size(0) <= 8:
        return linear(x)
    return torch.cat([linear(part) for part in x.split(8, dim=0)], dim=0)


def _batches():
    if os.getenv("H3_VAE_FUSION") == "1" and os.getenv("H3_VAE_FULL_BATCH") == "1":
        return _FULL_BATCHES
    return _BATCHES


def _whole(linear, x):
    return linear(x)


def _attention(attn, x, rope, project, ops=None, packed_qkv=None, defer_out=False):
    batch, seq, _ = x.shape
    if packed_qkv is not None and x.is_contiguous():
        oq, ok, ov = ops.qkv_pack(x, *packed_qkv, *rope)
    else:
        qkv = project(attn.to_qkv, x).view(batch, seq, 16, 192)
        if ops is not None and qkv.is_contiguous():
            oq, ok, ov = ops.pack(qkv, *rope)
        else:
            q, k, v = qkv.chunk(3, dim=-1)
            oq = x.new_empty((batch, 16, seq, 64))
            ok = torch.empty_like(oq)
            _qk_bnsd[(batch * seq,)](q, k, rope[0], rope[1], oq, ok, seq, _EPS)
            ov = v.transpose(1, 2)
    if (seq in (256, 261) and batch in (1, 2, 3, 8, 28, 29, 32)
            and getattr(ops, "use_fa261", False) and packed_qkv is not None
            and oq.is_contiguous() and ok.is_contiguous() and ov.is_contiguous()):
        out = ops.fa261(oq, ok, ov)
    else:
        out = F.scaled_dot_product_attention(oq, ok, ov)
    if (defer_out and getattr(ops, "bnsd_out", False) and out.is_contiguous()
            and out.shape == (batch, 16, seq, 64)):
        return out
    out = out.transpose(1, 2).reshape(batch, seq, 1024)
    return out.contiguous() if defer_out else project(attn.to_out, out)


def _supported(x, rope):
    return (not torch.is_grad_enabled() and x.ndim == 3 and x.shape[0] in _batches()
            and x.shape[1] in (256, 261) and x.shape[2] == 1024
            and x.dtype == torch.bfloat16 and x.device.type == "npu" and x.is_contiguous()
            and len(rope) == 2 and all(t.shape == (1, x.size(1), 1, 32)
                                       and t.device == x.device and t.dtype == x.dtype
                                       and t.is_contiguous() for t in rope))


def _install_block(block, *, ops=None, next_weight=None, packed_w1=None,
                   packed_qkv=None, packed_out=None, packed_w2=None):
    native = block.forward
    project = _whole if _batches() == _FULL_BATCHES else _split8
    w1, w2 = block.norm1.weight, block.norm2.weight
    if (os.getenv("H3_VAE_RMS_NORM", "1") != "1"
            or any(w.dtype != torch.bfloat16 or not w.is_contiguous() for w in (w1, w2))):
        w1 = w1.detach().float().contiguous()
        w2 = w2.detach().float().contiguous()

    @wraps(native)
    def forward(x, rope):
        if not _supported(x, rope) or w1.device != x.device:
            return native(x, rope)
        pending = _next_norm.get()
        fused = ops is not None and pending is not None
        if fused and pending and pending[0] is x and pending[1] is w1:
            norm = pending[2]
        else:
            norm = _rms(x, w1)
        defer_out = fused and packed_out is not None
        attn = _attention(block.attn, norm, rope, project, ops, packed_qkv, defer_out)
        if defer_out:
            x = ops.proj_scale(attn, *packed_out, x, block.scale1)
            norm = ops.rms_only(x, w2)
        elif fused:
            x, norm = ops.residual_rms(x, attn, block.scale1, w2)
        else:
            x = x + attn * block.scale1
            norm = _rms(x, w2)
        if packed_w1 is not None and norm.is_contiguous():
            hidden = ops.w1_swiglu(norm, *packed_w1)
        else:
            hidden = block.ff.w1(norm)
            if x.device.type == "npu" and os.getenv("H3_VAE_SWIGLU", "1") == "1":
                import torch_npu
                hidden = torch_npu.npu_swiglu(hidden, -1)
            else:
                gate, up = hidden.chunk(2, dim=-1)
                hidden = F.silu(gate).mul_(up)
        if fused and packed_w2 is not None and hidden.is_contiguous():
            x = ops.proj_scale(hidden, *packed_w2, x, block.scale2)
            if next_weight is not None:
                _next_norm.set((x, next_weight, ops.rms_only(x, next_weight)))
            return x
        delta = project(block.ff.w2, hidden)
        if fused and next_weight is not None:
            x, norm = ops.residual_rms(x, delta, block.scale2, next_weight)
            _next_norm.set((x, next_weight, norm))
            return x
        return x + delta * block.scale2

    block._h3_fused_forward = forward
    block.forward = forward


def _matches(block):
    a = block.attn
    return (a.heads == 16 and a.dim_head == 64
            and all(n.eps == _EPS for n in (block.norm1, block.norm2, a.norm_q, a.norm_k))
            and a.norm_q.weight is None and a.norm_k.weight is None
            and all(n.weight.shape == (1024,) for n in (block.norm1, block.norm2)))


def _aligned_decode(owner, fn, z):
    n = z.shape[0]
    if not (17 <= n < 32):
        return fn(z)
    # Each stream reuses its own scratch, in decoder submission order.
    stream = torch.npu.current_stream().npu_stream if z.device.type == "npu" else None
    key = (z.device, stream, z.dtype, z.shape[1:])
    pool = owner.__dict__.setdefault("_h3_tail_buffers", {})
    buf = pool.get(key)
    if buf is None:
        buf = pool[key] = z.new_empty((32, *z.shape[1:]))
    buf[:n].copy_(z)
    buf[n:].zero_()
    return fn(buf)[:n]


def _graph_decode(native):
    """One decoder, one submission stream and one fixed batch of 32 tiles."""
    state = None
    warmed = False

    def decode(x):
        nonlocal state, warmed
        if x.size(0) != 32:
            return native(x)
        if not warmed:
            result = native(x)
            warmed = True
            return result

        stream = torch.npu.current_stream().npu_stream
        if state is None:
            static_in = torch.zeros_like(x, memory_format=torch.contiguous_format)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                static_out = native(static_in)
            state = (stream, graph, static_in, static_out)
            print("[H3] VAE NPUGraph captured batch=32", flush=True)
        else:
            owner, graph, static_in, static_out = state
            if owner != stream or x.device != static_in.device:
                return native(x)
        # Capture with dummy zeros and supply the real tiles on every replay.
        static_in.copy_(x)
        graph.replay()
        # Tile views survive subsequent launches of this same graph.
        return static_out.clone()

    return decode


def _install_tail_padding(decoder):
    native = decoder.forward

    def full_batch(x):
        token = _next_norm.set(())
        try:
            return native(x)
        finally:
            _next_norm.reset(token)

    decode = _graph_decode(full_batch) if os.getenv("H3_VAE_GRAPH", "1") == "1" else full_batch

    @wraps(native)
    def forward(x):
        if (not torch.is_inference_mode_enabled() or not getattr(decoder, "_h3_fusion_ready", False)
                or x.ndim != 4 or x.shape[1:] != (24, 16, 16) or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or _batches() != _FULL_BATCHES):
            return native(x)
        if not torch.is_autocast_enabled("npu") or torch.get_autocast_dtype("npu") != torch.bfloat16:
            return _aligned_decode(decoder, full_batch, x)
        return _aligned_decode(decoder, decode, x)

    decoder._h3_fused_forward = forward
    decoder.forward = forward


def install_vae_fusion(vae):
    """Prepare only this decoder, after upstream has cast its weights on first decode."""
    if os.getenv("H3_VAE_FUSION", "1") != "1" or torch.is_grad_enabled():
        return
    decoder = getattr(vae, "decoder", vae)
    if getattr(decoder, "_h3_vae_fusion", False) or type(decoder).__name__ != "_ViT2dDecoder":
        return
    if decoder.x_embedder.weight.device.type != "npu" or triton is None:
        return
    blocks = decoder.transformer_blocks
    if (len(blocks) != 24 or decoder.pos_embed.dim != 32 or not all(map(_matches, blocks))
            or decoder.register_tokens.shape != (1, 4, 1024)):
        return

    def prepare(module, args):
        if not args:
            return
        x = args[0]
        tail = _batches() == _FULL_BATCHES and x.ndim == 4 and 17 <= x.shape[0] < 32
        if (torch.is_grad_enabled() or x.ndim != 4 or (x.shape[0] not in _batches() and not tail)
                or x.shape[1:] != (24, 16, 16) or x.device.type != "npu" or x.dtype != torch.bfloat16):
            return
        weights = [m.weight for m in module.modules() if isinstance(m, torch.nn.Linear)]
        if len(weights) != 98 or any(w.device != x.device or w.dtype != torch.bfloat16 for w in weights):
            return
        import torch_npu
        fuse = (_batches() == _FULL_BATCHES and os.getenv("H3_VAE_RMS_NORM", "1") == "1"
                and all(t.shape == (1024,) and t.device == x.device
                        and t.dtype == torch.bfloat16 and t.is_contiguous()
                        for b in blocks for t in (b.norm1.weight, b.norm2.weight, b.scale1, b.scale2)))
        ops = None
        if fuse:
            from vae_ascendc import current_ops
            ops = current_ops()
        packed = {}
        if (ops is not None and getattr(ops, "use_w1", False) and ops.cubes > 0
                and os.getenv("H3_VAE_SWIGLU", "1") == "1"):
            from vae_ascendc import pack_w1
            for block in blocks:
                linear = block.ff.w1
                if (linear.weight.shape == (8192, 1024) and linear.bias is not None
                        and linear.bias.shape == (8192,) and linear.bias.dtype == x.dtype):
                    raw = linear.weight.detach()
                    if torch_npu.get_npu_format(raw) == 29:
                        raw = torch_npu.npu_format_cast(raw, 2)
                    packed[block] = pack_w1(raw, linear.bias.detach())
        qkv_weights = {}
        if ops is not None and ops.cubes > 0 and ops.use_qkv:
            from vae_ascendc import pack_qkv
            for block in blocks:
                layer = block.attn.to_qkv
                if (layer.weight.shape != (3072, 1024) or layer.bias is None
                        or layer.bias.shape != (3072,) or layer.bias.dtype != x.dtype):
                    continue
                raw = layer.weight.detach()
                if torch_npu.get_npu_format(raw) == 29:
                    raw = torch_npu.npu_format_cast(raw, 2)
                qkv_weights[block] = pack_qkv(raw.contiguous(), layer.bias.detach())
        projections = {}
        if ops is not None and ops.cubes > 0 and (ops.use_out or ops.use_w2):
            from catlass_fc1 import pack_nz
            for block in blocks:
                for layer, enabled, width in ((block.attn.to_out, ops.use_out, 1024),
                                              (block.ff.w2, ops.use_w2, 4096)):
                    if (not enabled or layer.weight.shape != (1024, width) or layer.bias is None
                            or layer.bias.shape != (1024,) or layer.bias.dtype != x.dtype
                            or layer.bias.device != x.device):
                        continue
                    raw = layer.weight.detach()
                    if torch_npu.get_npu_format(raw) == 29:
                        raw = torch_npu.npu_format_cast(raw, 2)
                    projections[layer] = pack_nz(raw.contiguous()), layer.bias.detach().float().contiguous()
        for w in weights:
            if torch_npu.get_npu_format(w) != 29:
                w.data = torch_npu.npu_format_cast(w.data, 29)
        for i, block in enumerate(blocks):
            next_weight = blocks[i + 1].norm1.weight if ops is not None and i + 1 < len(blocks) else None
            _install_block(block, ops=ops, next_weight=next_weight, packed_w1=packed.get(block),
                           packed_qkv=qkv_weights.get(block), packed_out=projections.get(block.attn.to_out),
                           packed_w2=projections.get(block.ff.w2))
        handle.remove()
        module._h3_fusion_ready = True
        if ops is not None and hasattr(ops.lib, "queued_stitch"):
            module._h3_stitch_ops = ops
        status = f"active (cores={ops.cores})" if ops is not None else "inactive"
        print(f"[H3] VAE AscendC VaeOps {status}", flush=True)
        mode = "full batch" if _batches() == _FULL_BATCHES else "split8 QKV/attn out/FF w2"
        print(f"[H3] VAE fusion installed: {len(blocks)} blocks, {len(weights)} NZ linears, {mode}", flush=True)

    if _batches() == _FULL_BATCHES and "forward" not in decoder.__dict__:
        _install_tail_padding(decoder)
        _install_stitch(vae)
    handle = decoder.register_forward_pre_hook(prepare)
    decoder._h3_fusion_prepare = prepare
    decoder._h3_vae_fusion = True


@cache
def _stitch_weights(device, dtype):
    ramp = torch.arange(64, device=device, dtype=dtype) / 64
    return torch.cat((1 - ramp, ramp))


def _pack_stitch_tiles(tiles):
    if len(tiles) == 441:
        first = tiles[0]
        shape = (1, 3, 1, 256, 256)
        if first.shape == shape and first.is_contiguous() and first.storage_offset() == 0:
            stride = first.numel()
            storage = first.untyped_storage().data_ptr()
            if all(tile.shape == shape and tile.is_contiguous()
                   and tile.device == first.device and tile.dtype == first.dtype
                   and tile.untyped_storage().data_ptr() == storage
                   and tile.storage_offset() == i * stride
                   for i, tile in enumerate(tiles)):
                return first.as_strided((441, *shape), (stride, *first.stride()))
    return torch.stack(tiles)


def _stitch_tile_grid(x):
    # Pack overlapping windows once so each tile has independent pixels.
    grid = x.unfold(3, 16, 12).unfold(4, 16, 12).permute(3, 4, 0, 1, 2, 5, 6)
    return grid.contiguous().view(441, 1, 24, 1, 16, 16).unbind(0)


def _stitch441(ops, tiles):
    packed = _pack_stitch_tiles(tiles)
    weights = _stitch_weights(packed.device, packed.dtype)
    image = packed.new_empty((1, 3, 1, 4096, 4096))
    ops.lib.queued_stitch(ops.cores, (packed, weights, image))
    return image


@cache
def _rgb_offsets(device):
    # Byte offsets for Gather over three planar groups of 4 x 256 pixels.
    i = torch.arange(3072, dtype=torch.int32)
    return ((i % 3 * 1024 + i // 3) * 4).to(device)


def _stitch_rgb(ops, tiles):
    packed = _pack_stitch_tiles(tiles)
    weights = _stitch_weights(packed.device, packed.dtype)
    rgb = packed.new_empty((1, 4096, 4096, 3), dtype=torch.uint8)
    ops.lib.queued_stitch_rgb_u8(ops.cores, (packed, weights, _rgb_offsets(packed.device), rgb))
    return rgb


def _install_stitch(vae):
    """Specialize only this VAE's 21x21 decode. Keep the installed TP2 transport."""
    if (type(vae).__name__ != "MiniMaxH3ImageVAE" or "_tiled" in vae.__dict__
            or os.getenv("H3_VAE_STITCH", "1") != "1"):
        return
    native = vae._tiled
    source = native.__globals__
    if source.get("MINIMAX_H3_IMAGE_VAE_RATIO") != 16:
        return

    @wraps(native)
    def tiled(x, fn, *, latent_in, group=None):
        ops = getattr(vae.decoder, "_h3_stitch_ops", None)
        if (not latent_in or ops is None or not torch.is_inference_mode_enabled()
                or x.shape != (1, 24, 1, 256, 256) or x.device.type != "npu"
                or x.dtype != torch.float32 or not x.is_contiguous()
                or vae.tile_size != 256 or vae.tile_overlap_min != 64
                or fn != vae._decode_tile or not torch.is_autocast_enabled("npu")
                or torch.get_autocast_dtype("npu") != torch.bfloat16):
            return native(x, fn, latent_in=latent_in, group=group)
        # 192 pixels per step, with a final full 256-pixel tile in each axis.
        tiles = _stitch_tile_grid(x)
        outputs = source["_run_tiles"](tiles, fn, group)
        if all(t.shape == (1, 3, 1, 256, 256) and t.dtype == torch.float32
               and t.device == x.device for t in outputs) and len(outputs) == 441:
            from dual_die import StitchedRGB, post_owner
            if (post_owner.get() is vae and hasattr(ops.lib, "queued_stitch_rgb_u8")
                    and source.get("_IMAGENET_STD") == (0.229, 0.224, 0.225)
                    and source.get("_IMAGENET_MEAN") == (0.485, 0.456, 0.406)):
                raise StitchedRGB(_stitch_rgb(ops, outputs))
            return _stitch441(ops, outputs)
        rows = [outputs[i:i + 21] for i in range(0, 441, 21)]
        return source["_assemble_tiles"](rows, [64] * 20, [64] * 20)

    vae._tiled = tiled
