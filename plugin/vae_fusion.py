"""Instance-local MiniMax H3 ViT decoder fusion for BF16 inference on Ascend."""
import os
from functools import wraps

import torch
import torch.nn.functional as F

# Also used by the separate split-linear plugin when both paths are installed.
EXACT_FULL32_SUFFIXES = ("x_embedder", "ff.w1", "proj_out")
_BATCHES = (32,)
_FULL_BATCHES = (8, 28, 29, 32)
_EPS = 1e-5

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


def _attention(attn, x, rope, project):
    batch, seq, _ = x.shape
    qkv = project(attn.to_qkv, x).view(batch, seq, 16, 192)
    q, k, v = qkv.chunk(3, dim=-1)
    oq = x.new_empty((batch, 16, seq, 64))
    ok = torch.empty_like(oq)
    _qk_bnsd[(batch * seq,)](q, k, rope[0], rope[1], oq, ok, seq, _EPS)
    out = F.scaled_dot_product_attention(oq, ok, v.transpose(1, 2))
    return project(attn.to_out, out.transpose(1, 2).reshape(batch, seq, 1024))


def _supported(x, rope):
    return (not torch.is_grad_enabled() and x.ndim == 3 and x.shape[0] in _batches()
            and x.shape[1] in (256, 261) and x.shape[2] == 1024
            and x.dtype == torch.bfloat16 and x.device.type == "npu" and x.is_contiguous()
            and len(rope) == 2 and all(t.shape == (1, x.size(1), 1, 32)
                                       and t.device == x.device and t.dtype == x.dtype
                                       and t.is_contiguous() for t in rope))


def _install_block(block):
    native = block.forward
    project = _whole if _batches() == _FULL_BATCHES else _split8
    w1 = block.norm1.weight.detach().float().contiguous()
    w2 = block.norm2.weight.detach().float().contiguous()

    @wraps(native)
    def forward(x, rope):
        if not _supported(x, rope) or w1.device != x.device:
            return native(x, rope)
        x = x + _attention(block.attn, _rms(x, w1), rope, project) * block.scale1
        hidden = block.ff.w1(_rms(x, w2))
        if x.device.type == "npu" and os.getenv("H3_VAE_SWIGLU", "1") == "1":
            import torch_npu
            hidden = torch_npu.npu_swiglu(hidden, -1)
        else:
            gate, up = hidden.chunk(2, dim=-1)
            hidden = F.silu(gate).mul_(up)
        return x + project(block.ff.w2, hidden) * block.scale2

    block._h3_fused_forward = forward
    block.forward = forward


def _matches(block):
    a = block.attn
    return (a.heads == 16 and a.dim_head == 64
            and all(n.eps == _EPS for n in (block.norm1, block.norm2, a.norm_q, a.norm_k))
            and a.norm_q.weight is None and a.norm_k.weight is None
            and all(n.weight.shape == (1024,) for n in (block.norm1, block.norm2)))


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
        if (torch.is_grad_enabled() or x.ndim != 4 or x.shape[0] not in _batches()
                or x.shape[1:] != (24, 16, 16) or x.device.type != "npu" or x.dtype != torch.bfloat16):
            return
        weights = [m.weight for m in module.modules() if isinstance(m, torch.nn.Linear)]
        if len(weights) != 98 or any(w.device != x.device or w.dtype != torch.bfloat16 for w in weights):
            return
        import torch_npu
        for w in weights:
            if torch_npu.get_npu_format(w) != 29:
                w.data = torch_npu.npu_format_cast(w.data, 29)
        for block in blocks:
            _install_block(block)
        handle.remove()
        module._h3_fusion_ready = True
        if os.getenv("H3_VAE_GRAPH", "0") == "1" and not getattr(module, "_h3_vae_graph_wrapped", False):
            orig_dec = module.forward
            g_state = {"calls": 0, "graph": None, "in": None, "out": None}

            @wraps(orig_dec)
            def graphed_dec(*fargs, **fkwargs):
                if (fkwargs or len(fargs) != 1 or torch.is_grad_enabled()
                        or not isinstance(fargs[0], torch.Tensor)):
                    return orig_dec(*fargs, **fkwargs)
                inp = fargs[0]
                if inp.shape != (32, 24, 16, 16) or inp.dtype != torch.bfloat16 or inp.device.type != "npu":
                    return orig_dec(inp)
                if g_state["graph"] is not None:
                    g_state["in"].copy_(inp)
                    g_state["graph"].replay()
                    return g_state["out"].clone()
                g_state["calls"] += 1
                if g_state["calls"] == 1:
                    # First batch=32 call warms all Triton/NPU kernels eagerly
                    return orig_dec(inp)
                # Second batch=32 call (still inside warmup image req 0!) captures NPUGraph
                static_in = inp.clone()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    static_out = orig_dec(static_in)
                g_state["graph"] = g
                g_state["in"] = static_in
                g_state["out"] = static_out
                print("[H3] VAE NPUGraph captured for batch=32 (24 blocks)", flush=True)
                return static_out.clone()

            module.forward = graphed_dec
            module._h3_vae_graph_wrapped = True
        mode = "full batch" if _batches() == _FULL_BATCHES else "split8 QKV/attn out/FF w2"
        print(f"[H3] VAE fusion installed: {len(blocks)} blocks, {len(weights)} NZ linears, {mode}", flush=True)

    handle = decoder.register_forward_pre_hook(prepare)
    decoder._h3_fusion_prepare = prepare
    decoder._h3_vae_fusion = True
