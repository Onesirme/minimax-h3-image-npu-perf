"""Check BF16 residual boundaries and ControlNet fallback on a tiny stack."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from block_chain import install_chain


def gate(x, g, branch, idx):
    return (x.float() + g[idx].float() * branch.float()).bfloat16()


def norm(x, weight, shift, scale, idx, eps):
    z = torch.nn.functional.rms_norm(x.float(), (x.size(-1),), weight.float(), eps)
    return (z * (1 + scale[idx].float()) + shift[idx].float()).bfloat16()


class ChainTest(unittest.TestCase):
    @torch.inference_mode()
    def test_chain(self):
        calls = []
        def fused(x, g, branch, *args):
            calls.append(True)
            r = gate(x, g, branch, args[-2])
            return r, norm(r, *args)
        def baseline(x, **kwargs):
            return x + 1
        def attn(x, reference_kv_layer_index, factor):
            return x * (reference_kv_layer_index + factor)
        norm1 = NS(weight=torch.ones(5), variance_epsilon=1e-6)
        norm2 = NS(weight=torch.arange(5.), variance_epsilon=1e-5)
        blocks = [NS(layer_index=i, norm1=norm1, norm2=norm2, attn=attn,
                     adaln_proj=lambda t:t, mlp=torch.sin, forward=baseline) for i in range(3)]
        def forward(x, control_rows=None):
            for b in blocks:
                x = b.forward(x, t_emb=params, combined_indices=idx, factor=2)
            return x
        model = NS(blocks=blocks, forward=forward)
        install_chain(model, NS(indexed_gate=gate, rms_norm_indexed_scale_shift=norm,
                                indexed_gate_rms_norm_scale_shift=fused))
        idx = torch.tensor([2, 0, 0, 1])
        rng = torch.Generator().manual_seed(13)
        params = torch.randn(6, 3, 5, generator=rng).bfloat16()
        x = torch.randn(4, 5, generator=rng).bfloat16()
        expected = x
        for i in range(3):
            h = norm(expected, norm1.weight, *params[:2], idx, norm1.variance_epsilon)
            expected = gate(expected, params[2], attn(h, i, 2), idx)
            h = norm(expected, norm2.weight, *params[3:5], idx, norm2.variance_epsilon)
            expected = gate(expected, params[5], torch.sin(h), idx)
        self.assertTrue(torch.equal(model.forward(x=x), expected))
        self.assertEqual(len(calls), 5)
        self.assertTrue(torch.equal(model.forward(x=x, control_rows=x), ((x + 1) + 1) + 1))
        self.assertEqual(len(calls), 5)
        self.assertTrue(torch.equal(blocks[0].forward(x, t_emb=params, combined_indices=idx), x + 1))
