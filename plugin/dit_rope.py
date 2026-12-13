"""Apply H3's half-split 96D rotation to normalized 128D heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(X, Table, Y, HEADS: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    token = pid // (HEADS // TILE)
    head = (pid % (HEADS // TILE)) * TILE + tl.arange(0, TILE)
    base = (token * HEADS + head) * 128
    # Triton-Ascend supports the exact 48 lanes in each NeoX half.
    lane = tl.arange(0, 48)
    c = tl.load(Table + token * 96 + lane).to(tl.float32)
    s = tl.load(Table + token * 96 + 48 + lane).to(tl.float32)
    i = base[:, None] + lane[None, :]
    a = tl.load(X + i).to(tl.float32)
    b = tl.load(X + i + 48).to(tl.float32)
    tl.store(Y + i, a * c[None, :] - b * s[None, :])
    tl.store(Y + i + 48, b * c[None, :] + a * s[None, :])
    tail = base[:, None] + 96 + tl.arange(0, 32)[None, :]
    tl.store(Y + tail, tl.load(X + tail))


def rotate_into(x, table, out, tile=28):
    tokens, heads, _ = x.shape
    _rotate[(tokens * (heads // tile),)](x, table, out, heads, tile)
    return out


def rotate(x, table, tile=28):
    return rotate_into(x, table, torch.empty_like(x), tile)


@triton.jit
def _rotate_store(a, b, z, Table, Y, t, valid, dst, lane, tail):
    c = tl.load(Table + t * 96 + lane, valid, other=0.).to(tl.float32)
    sn = tl.load(Table + t * 96 + 48 + lane, valid, other=0.).to(tl.float32)
    u = (a * c[None, :] - b * sn[None, :]).to(tl.bfloat16).to(tl.float32)
    v = (b * c[None, :] + a * sn[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + dst + lane[None, :], u * 0.00390625)
    tl.store(Y + dst + 48 + lane[None, :], v * 0.00390625)
    tl.store(Y + dst + tail[None, :], z * 0.00390625)


@triton.jit
def _rotate_pack_into(X, Table, Y, start, used, padded: tl.constexpr):
    local = tl.program_id(0)
    t = start + local
    head = tl.arange(0, 28)
    src = ((local * 28 + head) * 128)[:, None]
    dst = ((head * padded + t) * 128)[:, None]
    valid = t < used
    lane = tl.arange(0, 48)
    tail = 96 + tl.arange(0, 32)
    a = tl.load(X + src + lane[None, :], valid, other=0.).to(tl.float32)
    b = tl.load(X + src + 48 + lane[None, :], valid, other=0.).to(tl.float32)
    z = tl.load(X + src + tail[None, :], valid, other=0.).to(tl.float32)
    _rotate_store(a, b, z, Table, Y, t, valid, dst, lane, tail)



def rotate_pack_into(x, table, out, start, used, count):
    _rotate_pack_into[(count,)](x, table, out, start, used, out.shape[2])
