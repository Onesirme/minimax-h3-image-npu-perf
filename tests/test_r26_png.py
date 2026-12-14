"""CPU-only stored PNG, buffer lifetime and fallback checks."""
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"plugin"))
import direct_png as png


@pytest.mark.parametrize("shape", [(1, 1), (1, 21845), (17, 1285), (3, 65536), (113, 211)])
def test_stored(shape, monkeypatch):
    monkeypatch.setenv("H3_STORED_PNG", "1")
    assert png._library() is not None
    rgb = np.random.default_rng(7).integers(256, size=(*shape, 3), dtype=np.uint8)
    ref = bytes(png.direct_png(rgb))
    monkeypatch.setattr(png, "direct_png", lambda x: pytest.fail("unexpected fallback"))
    first = png.encode_png(rgb)[0]
    buf = png._png_buffer(*shape)
    second = png.encode_png(255-rgb)[0]
    assert png._png_buffer(*shape) is buf and first != second
    assert base64.b64decode(first, validate=True) == ref


def test_fallback(monkeypatch):
    rgb = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    monkeypatch.setattr(png, "_library", lambda: None)
    monkeypatch.setattr(png, "pybase64", base64)
    for a in (rgb, rgb[:, ::-1]):
        assert base64.b64decode(png.encode_png(a)[0], validate=True) == png.direct_png(a)


def test_concurrent_encodes():
    inputs = [np.full((513, 257, 3), i, dtype=np.uint8) for i in range(16)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rgb, (text, _) in zip(inputs, pool.map(png.encode_png, inputs)):
            assert base64.b64decode(text, validate=True) == png.direct_png(rgb)
