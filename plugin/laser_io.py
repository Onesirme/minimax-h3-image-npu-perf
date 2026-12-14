import os
"""H3 Laser Attention I/O on A3. Keep the original dense MindIE-SD op."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, Y, used, padded, stride, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    # One head and BLOCK adjacent tokens. Head width is fixed at 128.
    pid = tl.program_id(0)
    head = pid % HEADS
    token = (pid // HEADS) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 128)
    src = token[:, None] * stride + head * 128 + lane[None, :]
    dst = (head * padded + token[:, None]) * 128 + lane[None, :]
    x = tl.load(X + src, mask=token[:, None] < used, other=0.0)
    tl.store(Y + dst, x.to(tl.float32) * 0.00390625)


@triton.jit
def _unpack(X, Y, total, padded, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    head = pid % HEADS
    token = (pid // HEADS) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 128)
    src = (head * padded + token[:, None]) * 128 + lane[None, :]
    dst = (token[:, None] * HEADS + head) * 128 + lane[None, :]
    x = tl.load(X + src)
    tl.store(Y + dst, x.to(tl.float32) * 256.0, mask=token[:, None] < total)


def pack(x, used, dtype, block=32):
    heads = x.shape[2]
    padded = (used + 255) // 256 * 256
    y = x.new_empty((1, heads, padded, 128), dtype=dtype)
    _pack[(heads * (padded // block),)](x, y, used, padded, x.stride(1), heads, block)
    return y


def unpack(x, total, block=32):
    _, heads, padded, width = x.shape
    y = x.new_empty((1, total, heads, width), dtype=torch.bfloat16)
    from ascendc_runtime import run
    if (x.shape == (1, 28, padded, 128) and 0 < total <= padded and padded % 32 == 0
            and run("unpack", (x, y), total, padded)):
        return y
    _unpack[(heads * triton.cdiv(total, block),)](x, y, total, padded, heads, block)
    return y


def laser(q, k, v, used, scale, block=64):
    total = q.shape[1]
    qh = pack(q, total, q.dtype, block)
    kh = pack(k, used, k.dtype, block)
    vh = pack(v, used, torch.float16, block)
    return laser_prepacked(qh, kh, vh, total, used, scale, block)


def laser_prepacked(qh, kh, vh, total, used, scale, block=64):
    from mindiesd.layers import _custom_ops as ops

    padding = (-used) % 256 or 2**31 - 1
    hp = os.getenv("H3_LASER_HP", "0") == "1"
    _, out = ops.laser_attention(
        qh, kh, vh, None, None, None, scale * 65536, qh.shape[1], "BNSD", 1.0, padding, 1, hp
    )
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention

        y = AscendLaserAttention.la_postprocess_output(out, qh.dtype, total, 128)
        return (y.transpose(1, 2) * 256).contiguous()
    return unpack(out, total, block)

@triton.jit
def _pack_v_chunk(X, Y, start, used, padded, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    h = pid % 28
    t = start + (pid // 28) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 128)
    src = t[:, None] * 10752 + 7168 + h * 128 + d[None, :]
    dst = (h * padded + t[:, None]) * 128 + d[None, :]
    x = tl.load(X + src, t[:, None] < used, other=0.)
    tl.store(Y + dst, (x.to(tl.float32) * 0.00390625).to(tl.float16))



def pack_v_chunk(packed, out, start, used, count):
    _pack_v_chunk[(28 * (count // 64),)](packed, out, start, used, out.shape[2], 64)
