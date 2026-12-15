"""CPU regressions for wave timing, VAE graph inputs and lossless HTTP data."""
import asyncio
import base64
from contextlib import nullcontext
import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

import direct_png
import fast_json
import image_wave
import vae_fusion


def test_one_worker_response_pace(monkeypatch):
    monkeypatch.setenv("H3_ASYNC_POSTPROC", "1")
    monkeypatch.setattr(fast_json, "_workers", lambda: 1)
    request = SimpleNamespace(response_format="b64_json", output_format="png")
    for override, seconds in ((None, .4), ("0", 0), ("1200", 1.2)):
        if override is None:
            monkeypatch.delenv("H3_POSTPROC_PACE_MS", raising=False)
        else:
            monkeypatch.setenv("H3_POSTPROC_PACE_MS", override)
        server = SimpleNamespace(_build_image_generation_response=lambda request: None)
        fast_json.install(server)
        response = server._build_image_generation_response(request=request)
        assert response.pace_s == seconds
        response.pool.shutdown()


def test_vae_graph_records_zeros_and_replays_real_input(monkeypatch):
    npu = Mock()
    npu.current_stream.return_value.npu_stream = 1
    npu.graph.return_value = nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    inputs = []

    def native(x):
        inputs.append(x.clone())
        out = x + 1
        npu.NPUGraph.return_value.replay.side_effect = lambda: out.copy_(x + 1)
        return out

    decode = vae_fusion._graph_decode(native)
    x = torch.arange(32).view(32, 1)
    assert torch.equal(decode(x), x + 1)
    first = decode(x + 100)
    second = decode(x + 200)
    assert len(inputs) == 2 and not inputs[1].count_nonzero()
    assert torch.equal(first, x + 101) and torch.equal(second, x + 201)
    npu.NPUGraph.assert_called_once()


def test_mixed_wave_neighbor_bits():
    branches = [SimpleNamespace(text_len=n, used_len=16384 + n, seq_len=p)
                for n, p in ((120, 16640), (296, 16896), (104, 16640))]
    plans = image_wave.documents(branches, "cpu")
    total = sum(b.seq_len for b in branches)
    token = image_wave._layout.set(plans)
    try:
        def native(_, q, k, v, *, max_seqlen, **kwargs):
            return q + v[:max_seqlen].mean()

        attention = image_wave.isolated_attention(native)
        x = torch.ones((total, 1), dtype=torch.bfloat16)
        ref = attention(None, x, x, x, num_requests=3).view(torch.int16)
        for start, end, _, _ in plans[total]:
            changed = x.clone()
            changed[start:end].fill_(7)
            out = attention(None, changed, changed, changed, num_requests=3).view(torch.int16)
            assert torch.equal(out[:start], ref[:start])
            assert torch.equal(out[end:], ref[end:])
            assert not torch.equal(out[start:end], ref[start:end])
    finally:
        image_wave._layout.reset(token)


def test_lossless_4k_framed_response(monkeypatch):
    monkeypatch.setenv("H3_STORED_PNG", "1")
    rgb = np.random.default_rng(45).integers(0, 256, (4096, 4096, 3), dtype=np.uint8)
    stash = {}
    token = direct_png._raw_b64_stash.set(stash)
    try:
        key, _ = direct_png.encode_png(rgb)
    finally:
        direct_png._raw_b64_stash.reset(token)
    response = fast_json._frame({"data": [{"b64_json": key}]}, stash)
    parts = []

    async def send(message):
        if "body" in message:
            parts.append(message["body"])

    asyncio.run(response({"type": "http"}, None, send))
    assert not stash and sum(map(len, parts)) == int(response.headers["content-length"])
    assert parts[0] == b'{"data":[{"b64_json":"' and parts[-1] == b'"}]}'
    data = base64.b64decode(b"".join(parts[1:-1]), validate=True)
    assert len(data) == 50339652
    with Image.open(io.BytesIO(data)) as im:
        im.verify()
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "PNG" and im.mode == "RGB"
        assert np.array_equal(np.asarray(im), rgb)
