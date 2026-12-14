"""CPU checks for the post-denoise TP2 text graph hook."""
from types import SimpleNamespace
from unittest.mock import Mock

import torch

import dual_die
import text_fusion


class EncoderModel:
    _h3_text_graph = True

    def __init__(self):
        self.lengths = []

    def __call__(self, embeds, positions):
        length = embeds.size(1)
        assert not torch.is_grad_enabled()
        assert embeds.shape == (3, length, 5120)
        assert embeds.dtype == torch.bfloat16 and not embeds.count_nonzero()
        assert torch.equal(positions, torch.arange(length).expand(3, 3, -1))
        self.lengths.append(length)


class Pipeline:
    text_encoder_tp_size = 2

    def __init__(self):
        self.text_encoder = SimpleNamespace(text_model=EncoderModel())
        self._uses_manual_component_offload = Mock(return_value=False)
        buf = torch.empty(3 * 512 * 5120, dtype=torch.bfloat16)
        self._h3_peer_ctx = SimpleNamespace(loc_bufs=[buf, buf], used=[False, False], ping=0)

    def _denoise(self):
        self._h3_peer_ctx.used = [True, True]
        self._h3_peer_ctx.ping += 2
        return 42


def test_post_denoise_captures_once(monkeypatch):
    import shm_ring
    import tp_overlap

    class Warmup(Pipeline):
        pass

    monkeypatch.setattr(shm_ring, "install_shm_ring", Mock())
    monkeypatch.setattr(dual_die, "ensure_layout", Mock())
    monkeypatch.setattr(tp_overlap, "maybe_trim_reserved", Mock())
    monkeypatch.delenv("H3_TEXT_GRAPH", raising=False)
    monkeypatch.setenv("H3_TEXT_PEER_HBM", "1")
    dual_die.prepare_dit_layout(Warmup)
    pipe = Warmup()
    for _ in range(2):
        assert pipe._denoise() == 42
        assert pipe.text_encoder.text_model.lengths == [128, 256, 384, 512]


def test_precapture_requires_peer_readiness_and_enabled_graph(monkeypatch):
    pipe = Pipeline()
    ctx = pipe._h3_peer_ctx
    monkeypatch.setenv("H3_TEXT_GRAPH", "1")
    monkeypatch.setenv("H3_TEXT_PEER_HBM", "1")
    for ctx.used, ctx.ping in (([False, True], 2), ([True, True], 3)):
        text_fusion.precapture_text_graphs(pipe)
    ctx.ping = 4
    for flag in ("H3_TEXT_GRAPH", "H3_TEXT_PEER_HBM"):
        monkeypatch.setenv(flag, "0")
        text_fusion.precapture_text_graphs(pipe)
        monkeypatch.setenv(flag, "1")
    assert not pipe.text_encoder.text_model.lengths
    ctx.loc_bufs = [buf[:3 * 384 * 5120] for buf in ctx.loc_bufs]
    text_fusion.precapture_text_graphs(pipe)
    assert pipe.text_encoder.text_model.lengths == [128, 256, 384]
