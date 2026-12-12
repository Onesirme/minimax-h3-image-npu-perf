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
    lane = tl.arange(0, 64)
    mask = lane < 48
    c = tl.load(Table + token * 96 + lane, mask, 0.0).to(tl.float32)
    s = tl.load(Table + token * 96 + 48 + lane, mask, 0.0).to(tl.float32)
    i = base[:, None] + lane[None, :]
    a = tl.load(X + i, mask[None, :], 0.0).to(tl.float32)
    b = tl.load(X + i + 48, mask[None, :], 0.0).to(tl.float32)
    tl.store(Y + i, a * c[None, :] - b * s[None, :], mask[None, :])
    tl.store(Y + i + 48, b * c[None, :] + a * s[None, :], mask[None, :])
    tail = base[:, None] + 96 + tl.arange(0, 32)[None, :]
    tl.store(Y + tail, tl.load(X + tail))


def rotate(x, table, tile=28):
    tokens, heads, _ = x.shape
    out = torch.empty_like(x)
    _rotate[(tokens * (heads // tile),)](x, table, out, heads, tile)
    return out
