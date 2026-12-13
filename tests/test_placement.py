"""Exact TP2 replica math and AdaLN membership, including cache misses."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from dit_placement import LocalProjection, StepTable


class Projection(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x), None


def make_table(budget=4096):
    layers = {"a": Projection(3, 6).bfloat16(), "b": Projection(3, 4).bfloat16()}
    cache = SimpleNamespace(
        max_bytes=budget,
        _signature=lambda layer: tuple((id(p), p._version) for p in layer.parameters()),
        _numerical_settings=lambda device: device,
    )
    return StepTable(layers, cache, lambda x: x.numpy().tobytes(), lambda hit, d: hit)


class Placement(unittest.TestCase):
    def test_column_bf16_keeps_shard_width(self):
        halves = [Projection(8, 4).bfloat16() for _ in range(2)]
        gather = Mock(side_effect=[torch.cat([getattr(h, name) for h in halves])
                                   for name in ("weight", "bias")])
        replica = LocalProjection(halves[0], gather)
        x = torch.randn(32, 8, dtype=torch.bfloat16)
        expected = torch.cat([h(x)[0] for h in halves], -1)
        with patch("torch.nn.functional.linear", wraps=torch.nn.functional.linear) as linear:
            self.assertTrue(torch.equal(replica(x)[0], expected))
            self.assertEqual([c.args[1].shape[0] for c in linear.call_args_list], [4, 4])

    def test_column(self):
        halves = [Projection(8, 4) for _ in range(2)]
        gather = Mock(side_effect=[torch.cat([getattr(h, name) for h in halves])
                                   for name in ("weight", "bias")])
        replica = LocalProjection(halves[0], gather)
        x = torch.arange(48.).view(6, 8)
        expected = torch.cat([h(x)[0] for h in halves], -1)
        torch.testing.assert_close(replica(x)[0], expected)
        self.assertEqual(gather.call_count, 2)

    def test_row(self):
        halves = [Projection(4, 3), Projection(4, 3, bias=False)]
        gather = Mock(return_value=torch.cat([h.weight for h in halves]))
        replica = LocalProjection(halves[0], gather, row=True)
        x = torch.arange(48.).view(6, 8)
        expected = halves[0](x[:, :4].contiguous())[0] + halves[1](x[:, 4:].contiguous())[0]
        self.assertTrue(torch.equal(expected, replica(x)[0]))
        self.assertEqual(gather.call_count, 1)

    @torch.inference_mode()
    def test_warm_and_cold(self):
        table = make_table()
        embed = lambda t: t[:, None].expand(-1, 3)
        table.prefill(embed, [1., .75, .5, 0.], "cpu")
        self.assertEqual(table.misses, 3)
        with patch.object(torch, "npu", Mock(), create=True):
            table.finish()
        self.assertFalse(table.warm)
        for t in (.25, .5, .125):
            x = embed(torch.tensor([t]))
            table.prepare(x)
            for name, layer in table.layers.items():
                value = table.project(name, layer, x, None)
                self.assertTrue(torch.equal(value, layer(torch.nn.functional.silu(x).bfloat16())[0]))
            with self.assertRaises(RuntimeError):
                table.project("a", table.layers["a"], x.clone(), None)
        self.assertEqual((table.hits, table.misses), (2, 4))

    @torch.no_grad()
    def test_vote_and_weight_change(self):
        table = make_table()
        x = torch.ones(1, 3)
        table.prepare(x)
        before = table.current["a"].clone()
        table.vote = lambda hit, d: False
        table.prepare(x)
        self.assertEqual((table.misses, len(table.entries), table.used), (2, 1, 20))
        table.layers["a"].bias.add_(5)
        table.vote = lambda hit, d: hit
        table.prepare(x)
        self.assertFalse(torch.equal(before, table.current["a"]))
        self.assertEqual((table.misses, len(table.entries), table.used), (3, 1, 20))
        self.assertFalse(table.warm)

    @torch.no_grad()
    def test_budget(self):
        table = make_table(1)
        table.prepare(torch.zeros(1, 3))
        self.assertFalse(table.entries)
        self.assertEqual(table.current["a"].shape, (1, 6))
