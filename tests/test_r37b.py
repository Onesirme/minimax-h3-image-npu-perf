"""Wave-level parity and TP2 transport contracts for paired 4K requests."""
from collections import deque
from contextlib import nullcontext
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import dual_die
import image_wave as wave
import vae_split


def test_async_draw_overlaps_text_and_preserves_bits(monkeypatch):
    monkeypatch.setenv("H3_ASYNC_RANDN", "1")
    monkeypatch.setenv("H3_WAVE_NOISE", "1")
    pipe = NS(device="cpu", _dit_rank=0, _vae_group=object())
    image = NS(_PATCH=(1, 2, 2), _LATENT_CHANNELS=24,
               minimax_h3_patchify_video_latent=lambda x, patch_size: x)
    module = "vllm_omni.diffusion.models.minimax_h3.batched_packing"
    monkeypatch.setitem(sys.modules, module, NS(minimax_h3_batched_forward_kwargs=None))
    monkeypatch.setattr(wave.dist, "get_world_size", lambda g: 2)
    monkeypatch.setattr(wave.dist, "get_rank", lambda g: 0)
    monkeypatch.setattr(wave.dist, "get_global_rank", lambda g, r: r)
    started, text = threading.Event(), threading.Event()
    draw = wave._cpu_noise
    workers, received = set(), []

    def background(p, slot):
        workers.add(threading.get_ident())
        started.set()
        assert text.wait(5)
        draw(p, slot)

    def encode_text(*args):
        assert started.wait(5)
        text.set()

    class EndWave(Exception):
        pass

    def broadcast(noise, **kwargs):
        assert text.is_set()
        received.append(noise)
        raise EndWave

    monkeypatch.setattr(wave, "_cpu_noise", background)
    monkeypatch.setattr(wave, "text_pair", encode_text)
    monkeypatch.setattr(wave.dist, "broadcast", broadcast)
    expected = []
    for seeds in ((3, 5, 3), (17, 9, 2), (6, 7)):
        started.clear()
        text.clear()
        parsed = [dict(canvas=(4096, 4096), generator_device="cpu", seed=s) for s in seeds]
        with torch.inference_mode(), pytest.raises(EndWave):
            wave.denoise_pair(pipe, parsed, image)
        expected.append(torch.cat([torch.randn((1, 24, 1, 256, 256),
                                  generator=torch.Generator(device="cpu").manual_seed(s))
                                   for s in seeds]))
    assert len(workers) == 1 and threading.get_ident() not in workers
    for x, y in zip(received, expected, strict=True):
        assert torch.equal(x.view(torch.int32), y.view(torch.int32))
    assert wave._start_noise(pipe, parsed[:1], image) is None
    monkeypatch.setattr(wave.dist, "get_rank", lambda g: 1)
    assert wave._start_noise(pipe, parsed, image) is None
    monkeypatch.setattr(wave.dist, "get_rank", lambda g: 0)
    monkeypatch.setenv("H3_ASYNC_RANDN", "0")
    assert wave._start_noise(pipe, parsed, image) is None


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_wave_rgb_and_tile_routing(monkeypatch, batch):
    monkeypatch.setenv("H3_VAE_IMG_PAR", "1")
    monkeypatch.setenv("H3_TILE_CHUNK", "32")
    monkeypatch.setenv("H3_TILE_BATCH", "8")
    group = object()
    sent, wire, seen = [], deque(), [[], []]
    stream = Mock()
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: stream), raising=False)
    monkeypatch.setattr(wave, "_pinned_rgb", lambda shape, i: torch.empty(shape, dtype=torch.uint8))
    monkeypatch.setattr(vae_split, "split_linear_decode",
                        lambda src, tiles, fn, chunk, n: nullcontext((fn, 32)))
    monkeypatch.setattr(dual_die, "split_linear_decode", vae_split.split_linear_decode)

    def send(x, dst, group):
        assert dst == 4
        wire.append(x.clone())
        sent.append(x.dtype)
        return Mock()

    def recv(x, src, group):
        assert src == 5
        return NS(wait=lambda: x.copy_(wire.popleft()))

    dist = NS(is_initialized=lambda: True, get_world_size=lambda g: 2, get_rank=lambda g: rank,
              get_global_rank=lambda g, r: 4 + r, isend=send, irecv=recv)
    monkeypatch.setattr(wave, "dist", dist)
    source = NS(dist=dist, _group_world=lambda g: (1, 0) if g is None else (2, rank),
                _run_tiles=Mock(side_effect=AssertionError))
    source._run_tiles = vae_split.local_tiles(source)
    source._run_tiles = dual_die.tp2_tiles(source, 32, 8)

    class VAE:
        def _decode_tile(self, x):
            seen[rank].append(x.flatten().tolist())
            return x

        def decode_latent(self, z, group, use_cuda_graph):
            tiles = source._run_tiles(list(z.split(1)), self._decode_tile, group)
            return torch.cat(tiles).reshape(1, 1, 21, 21).expand(1, 3, 21, 21)

    image = NS(check_request_cancellation=lambda: None, _LATENT_CHANNELS=24, _PATCH=(1, 2, 2),
               minimax_h3_unpatchify_video_tokens=lambda x, **kw: x,
               minimax_h3_quantize_image=lambda x: x.remainder(251).byte(), DiffusionOutput=NS)
    parsed = [dict(canvas=(4096, 4096), width=4096, height=4096)] * batch
    rows = [(torch.arange(441) + i * 441).view(441, 1, 1, 1, 1) for i in range(batch)]
    token = wave.wave_p2p.set(True)
    try:
        for rank in (1, 0):
            pipe = NS(vae=VAE(), _vae_group=group, _vae_cuda_graph=False, _dit_rank=rank)
            with torch.inference_mode():
                results = wave._decode_wave(pipe, rows, parsed, image)
            assert vae_split.local_owner.get() is None
            if rank:
                assert all(r.output is None for r in results)
            else:
                for row, result in zip(rows, results, strict=True):
                    ref = row.reshape(1, 21, 21, 1).remainder(251).byte().expand(-1, -1, -1, 3)
                    assert torch.equal(result.output, ref)
            expected = []
            if batch >= 2:
                expected = [32] * 6 + [29] + [32] * 6 + [28]
                assert sorted(sum(seen[rank][:14], [])) == rows[rank].flatten().tolist()
            if batch != 2:
                expected += [32] * 6 + [29 - rank]
                assert sum(seen[rank][-7:], []) == rows[-1][rank::2].flatten().tolist()
            assert [len(x) for x in seen[rank]] == expected
        assert not wire
        assert sent == [torch.uint8] * (batch > 1) + [torch.float32] * (7 if batch != 2 else 0)
        monkeypatch.setenv("H3_VAE_IMG_PAR", "0")
        assert not wave._parallel_images(pipe, parsed)
        monkeypatch.setenv("H3_VAE_IMG_PAR", "1")
        pipe._vae_group = None
        assert not wave._parallel_images(pipe, parsed)
    finally:
        wave.wave_p2p.reset(token)
