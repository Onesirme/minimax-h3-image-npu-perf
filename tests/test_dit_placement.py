"""CPU checks for per-shard lifetime and exact BF16 AdaLN output."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.multiprocessing.reductions import StorageWeakRef

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from dit_placement import StepTable


class Projection(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class StreamingPlacement(unittest.TestCase):
    @torch.no_grad()
    def test_each_storage_released_before_next_layer(self):
        # A detached alias would keep the storage alive even after the original
        # Parameter object was replaced. Check the storage itself.
        layers = {str(i): Projection(4, 8, dtype=torch.bfloat16) for i in range(51)}
        x = torch.tensor([[0.0, -1.0, 0.5, 2.0]])
        projected = torch.nn.functional.silu(x).bfloat16()
        expected = {k: layer(projected)[0].clone() for k, layer in layers.items()}
        refs = [[StorageWeakRef(p.untyped_storage()) for p in layer.parameters()] for layer in layers.values()]
        checked = []

        class Observed(dict):
            def values(inner):
                if checked:
                    yield from super().values()
                    return
                for i, layer in enumerate(super().values()):
                    if i:
                        self.assertTrue(all(ref.expired() for ref in refs[i - 1]), i)
                    self.assertTrue(all(not ref.expired() for ref in refs[i]), i)
                    checked.append(i)
                    yield layer

        cache = SimpleNamespace(max_bytes=65536, _signature=lambda m: tuple(p._version for p in m.parameters()),
                                _numerical_settings=lambda device: device)
        table = StepTable(Observed(layers), cache, lambda t: t.numpy().tobytes(), lambda hit, device: hit)
        self.assertEqual(checked, list(range(51)))
        self.assertTrue(all(ref.expired() for pair in refs for ref in pair))
        self.assertFalse(table.warm)
        for _ in range(2):
            table.prepare(x)
            for key, layer in layers.items():
                self.assertTrue(torch.equal(table.project(key, layer, x, None), expected[key]))
        self.assertEqual((table.misses, table.hits), (1, 1))
