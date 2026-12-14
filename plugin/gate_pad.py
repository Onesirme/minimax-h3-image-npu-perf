"""Use exact-width loads and stores but keep the reference FP32 reduction tree."""

import torch, triton
import triton.language as tl
from triton.language.extra.cann import extension as ext


@triton.jit
def _gate(R, G, B, W, H, S, I, O, Y, rs, gs, bs, hs, ss, is_, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 5376)
    idx = tl.load(I + row * is_).to(tl.int32)
    a = tl.load(R + row * rs + lane).to(tl.float32)
    g = tl.load(G + idx * gs + lane).to(tl.float32)
    b = tl.load(B + row * bs + lane).to(tl.float32)
    z = (a + g * b).to(tl.bfloat16)
    tl.store(O + row * 5376 + lane, z)
    x = z.to(tl.float32)
    # A direct 5376-lane sum changes BF16 results near rounding boundaries.
    padded = ext.insert_slice(tl.full((8192,), 0.0, tl.float32), x * x, [0], [5376], [1])
    variance = tl.sum(padded, axis=0) / 5376
    w = tl.load(W + lane).to(tl.float32)
    shift = tl.load(H + idx * hs + lane).to(tl.float32)
    scale = tl.load(S + idx * ss + lane).to(tl.float32)
    y = x * tl.rsqrt(variance + EPS) * w * (1.0 + scale) + shift
    tl.store(Y + row * 5376 + lane, y)


def padded_norm(r, g, b, w, h, s, i, eps):
    o = torch.empty_like(r)
    y = torch.empty_like(r)
    return padded_norm_into(r, g, b, w, h, s, i, eps, o, y)


def padded_norm_into(r, g, b, w, h, s, i, eps, o, y):
    from ctypes import c_float
    from ascendc_runtime import run
    if (r.ndim == 2 and len(r) > 0 and r.shape == b.shape == o.shape == y.shape == (len(r), 5376)
            and w.shape == (5376,) and i.shape == (len(r),)
            and all(t.ndim == 2 and t.shape[1] == 5376 and t.stride(1) == 1 for t in (g, h, s))
            and run("gate", (r, g, b, w, h, s, i, o, y), len(r), i.element_size() // 4, c_float(eps))):
        return o, y
    _gate[(r.shape[0],)](
        r,
        g,
        b,
        w,
        h,
        s,
        i,
        o,
        y,
        r.stride(0),
        g.stride(0),
        b.stride(0),
        h.stride(0),
        s.stride(0),
        i.stride(0),
        eps,
        num_warps=8,
    )
    return o, y


@triton.jit
def _gate_p2p(R, G, B, P, W, H, S, I, O, Y, rs, gs, bs, ps, hs, ss, is_, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 5376)
    idx = tl.load(I + row * is_).to(tl.int32)
    a = tl.load(R + row * rs + lane).to(tl.float32)
    g = tl.load(G + idx * gs + lane).to(tl.float32)
    b = (tl.load(B + row * bs + lane).to(tl.bfloat16) + tl.load(P + row * ps + lane).to(tl.bfloat16)).to(tl.float32)
    z = (a + g * b).to(tl.bfloat16)
    tl.store(O + row * 5376 + lane, z)
    x = z.to(tl.float32)
    padded = ext.insert_slice(tl.full((8192,), 0.0, tl.float32), x * x, [0], [5376], [1])
    variance = tl.sum(padded, axis=0) / 5376
    w = tl.load(W + lane).to(tl.float32)
    shift = tl.load(H + idx * hs + lane).to(tl.float32)
    scale = tl.load(S + idx * ss + lane).to(tl.float32)
    y = x * tl.rsqrt(variance + EPS) * w * (1.0 + scale) + shift
    tl.store(Y + row * 5376 + lane, y)


def p2p_gate_into(r, g, b, p, w, h, s, i, eps, o, y, cores=None):
    from ctypes import c_float
    from ascendc_runtime import run
    if (r.ndim == 2 and len(r) > 0 and r.shape == b.shape == p.shape == o.shape == y.shape == (len(r), 5376)
            and w.shape == (5376,) and i.shape == (len(r),)
            and all(t.ndim == 2 and t.shape[1] == 5376 and t.stride(1) == 1 for t in (g, h, s))
            and run("gate_p2p", (r, g, b, p, w, h, s, i, o, y), len(r), i.element_size() // 4, c_float(eps), cores=cores)):
        return o, y
    _gate_p2p[(r.shape[0],)](
        r,
        g,
        b,
        p,
        w,
        h,
        s,
        i,
        o,
        y,
        r.stride(0),
        g.stride(0),
        b.stride(0),
        p.stride(0),
        h.stride(0),
        s.stride(0),
        i.stride(0),
        eps,
        num_warps=8,
    )
    return o, y
