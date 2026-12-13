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
