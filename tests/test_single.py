"""Ordering, fallback and failures for the A3 single-image schedule."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from block_chain import gate_impl
from dit_io import pipelined_qkv


class SingleImageTests(unittest.TestCase):
    def test_gate_cpu(self):
        native, tuned = Mock(return_value="original"), Mock()
        r = torch.ones(2, 8)
        self.assertEqual(gate_impl(native, tuned)(r, r, r, r, r, r, r, 1e-6), "original")
        tuned.assert_not_called()

    @torch.inference_mode()
    def test_partial_chunk(self):
        events = []
        main = NS(wait_stream=lambda stream: events.append("join"))
        aux = NS(wait_stream=lambda stream: events.append("ready"))
        npu = NS(current_stream=lambda d: main, stream=lambda s: nullcontext())
        x = torch.arange(789.).view(-1, 1)
        w = torch.arange(10752.).view(-1, 1) % 11
        table = (x % 7)[:, :, None]
        def norm(y, weight):
            return y * weight
        def rotate(y, t, out):
            events.append(len(t))
            out.copy_(y + t)
        with patch.object(torch, "npu", npu, create=True):
            qr, kr, v, q, k = pipelined_qkv(x, w, table, 2, 3, norm, aux, rotate)
        ref = (x @ w.T).view(len(x), 84, 128).chunk(3, dim=1)
        for actual, expected in zip((q, k, v), ref):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(qr, ref[0] * 2 + table))
        self.assertTrue(torch.equal(kr, ref[1] * 3 + table))
        self.assertEqual(events, ["ready", 256, 256] * 3 + ["ready", 21, 21, "join"])

    def test_failure_joins_stream(self):
        main, aux = Mock(), Mock()
        npu = NS(current_stream=lambda d: main, stream=lambda s: nullcontext())
        with patch.object(torch, "npu", npu, create=True), self.assertRaisesRegex(RuntimeError, "failed"):
            pipelined_qkv(torch.ones(2, 1), torch.ones(10752, 1), torch.zeros(2, 96),
                          2, 3, Mock(side_effect=RuntimeError("failed")), aux, Mock())
        main.wait_stream.assert_called_once_with(aux)
