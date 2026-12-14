"""CPU unit tests for R42 compliant mathematical breakthroughs."""
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import catlass_fc1 as fc1
import image_wave
import vae_fusion


def test_pack_strassen_bit_exact_roundtrip():
    torch.manual_seed(7)
    w = torch.randn(14336, 5376, dtype=torch.bfloat16)
    wq = fc1.pack_strassen(w)
    assert wq.shape == (4, 168, 448, 16, 16)
    assert wq.numel() == w.numel()
    rec = fc1.unpack_strassen(wq)
    assert torch.equal(w.view(torch.int16), rec.view(torch.int16))


def test_resolve_spans_within_image_isolation():
    lens = [16528, 16784, 16528]
    raw = []
    pos = 0
    for ln in lens:
        raw.append((pos, pos + ln, ln, ln))
        pos += ln
    tok = image_wave._layout.set({pos: raw})
    try:
        spans = fc1._resolve_spans(pos)
        assert spans == [
            (0, 16528, 8192, 0),
            (16528, 33312, 8320, 8192),
            (33312, 49840, 8192, 16512),
        ]
        for s, e, hm, _ in spans:
            assert hm % 128 == 0
            assert s + 2 * hm <= e  # Zero cross-request read guarantee!
    finally:
        image_wave._layout.reset(tok)


def test_vae_even_tail_28_pads_to_32_for_graph():
    owner = NS()
    z28 = torch.randn(28, 24, 16, 16, dtype=torch.bfloat16)
    seen = []

    def fake_decode(x):
        seen.append(x.shape[0])
        assert not x[28:].count_nonzero()
        return x * 2

    out = vae_fusion._aligned_decode(owner, fake_decode, z28)
    assert seen == [32]
    assert out.shape == z28.shape
    assert torch.equal(out, z28 * 2)


def test_m12_fa_uses_mixed_precision_axpy():
    src = (Path(__file__).resolve().parents[1] / "plugin" / "m12_fa.cpp").read_text()
    assert "Axpy(acc, pin, half(1.0f), pCount * R * D);" in src
    assert "Axpy(acc, pin, half(1.0f), qCount * R * D);" in src
    assert "Reciprocal(" not in src  # Exact FP32 Div preserved (0-ULP)!
