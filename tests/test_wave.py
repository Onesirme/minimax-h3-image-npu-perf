"""CPU invariants for paired inference. No model downloads required."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugin"))
import image_wave as wave
from tp_overlap import project_chunks


class WaveTests(unittest.TestCase):
    def test_split_no_cross_request(self):
        # Unequal real lengths and suffix padding on both requests.
        blocks = [NS(text_len=2, seq_len=8, used_len=5), NS(text_len=4, seq_len=9, used_len=7)]
        plans = wave.documents(blocks, "cpu")
        def attention(self, q, k, v, *, cu_seqlens, max_seqlen, packed_total):
            assert len(q) == packed_total and cu_seqlens[1].item() == max_seqlen
            return q + v[:max_seqlen].mean(0)
        wrapped = wave.isolated_attention(attention)
        marker = wave._layout.set(plans)
        try:
            for total, first_end, second_start in [(17, 5, 8), (6, 2, 2)]:
                x = torch.arange(total, dtype=torch.float32)[:, None, None]
                def compute():
                    return wrapped(None, x, x, x, num_requests=2)
                y = compute()
                x[second_start:] += 500
                z = compute()
                self.assertTrue(torch.equal(y[:first_end], z[:first_end]))
                self.assertFalse(torch.equal(y[second_start:], z[second_start:]))
                x[first_end:second_start] += 800
                self.assertTrue(torch.equal(z[:first_end], compute()[:first_end]))
        finally:
            wave._layout.reset(marker)
        with self.assertRaises(ValueError):
            wrapped(None, x, x, x, num_requests=2)

    def test_native_single(self):
        def native(self, q, k, v, **kw):
            return q
        x = torch.ones((2, 3))
        self.assertIs(wave.isolated_attention(native)(None, x, x, x, num_requests=1), x)

    def test_text_padding_and_positions(self):
        class Model:
            def embed_tokens(self, ids):
                return ids.float().unsqueeze(-1)
            def __call__(self, x, pos):
                assert pos.shape == (3, 2, 4)
                assert pos[2, 1].tolist() == [0, 1, 2, 3]
                return x.cumsum(1)
        enc = NS(image_token_id=900, video_token_id=901, text_model=Model(), load_to_device=lambda: None)
        pipe = NS(device="cpu", tokenizer=None, text_encoder_tp_size=2, text_encoder=enc,
                  _uses_manual_component_offload=lambda e: False)
        image = NS(minimax_h3_image_presentation=lambda _, prompt, **kw: (torch.tensor(prompt), None, len(prompt)),
                   _broadcast_tensor=lambda x, **kw: x)
        with patch.dict(os.environ, {"H3_PAIR_TEXT": "1"}):
            states = wave.text_pair(pipe, [{"prompt": [7, 3]}, {"prompt": [6, 1, 4, 9]}], image)
        self.assertEqual(states[0][0].flatten().tolist(), [7, 10])
        self.assertEqual(states[1][0].flatten().tolist(), [6, 7, 11, 20])

    def test_chunked_reduce(self):
        events = []
        def reduce(z):
            events.append("launch")
            def wait():
                events.append("wait")
                z.mul_(2)
            return NS(wait=wait)
        x = torch.arange(5397, dtype=torch.float32).view(1799, 3)
        w = torch.arange(15, dtype=x.dtype).view(5, 3)
        for chunks in (2, 3, 4):
            events.clear()
            y = project_chunks(x, w, reduce, chunks)
            self.assertTrue(torch.equal(y, (x @ w.t())*2))
            self.assertEqual(events, ["launch"]*chunks + ["wait"]*chunks)

    def test_failure_drains_inflight(self):
        finished = []
        def send(z):
            if z[0, 0] == 256:
                raise ValueError("send failed")
            return NS(wait=lambda: finished.append(True))
        with self.assertRaises(ValueError):
            project_chunks(torch.arange(500.).view(-1, 1), torch.ones(1, 1), send, 2)
        self.assertEqual(finished, [True])
