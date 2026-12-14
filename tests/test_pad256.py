import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import pad256
import tp_overlap


class Pad256(unittest.TestCase):
    def test_tail_and_collectives(self):
        for m in (16528, 33056, 49584):
            x, w = torch.ones(m, 2), torch.ones(3, 2)
            lengths = []
            def reduce(y):
                lengths.append(len(y))
                return Mock()
            with patch.object(pad256, "enabled", return_value=True):
                y = tp_overlap.project_chunks(x, w, reduce, 8)
            self.assertEqual(sum(lengths), m)
            self.assertEqual(y.shape, (m, 3))
            self.assertTrue(torch.equal(y, x @ w.t()))

    def test_fc1_gate_storage(self):
        r = torch.ones(19, 2)
        y = pad256.gate_output(r)
        y.copy_(r)
        full = y._h3_fc1_padded
        self.assertEqual(full.data_ptr(), y.data_ptr())
        self.assertEqual(len(full), 256)
        self.assertFalse(full[len(y):].any())
        self.assertTrue(torch.equal(full, pad256.cat_rows(r)))
        layer = NS(forward=Mock(return_value="native"))
        pad256.wrap_fc1(layer)
        self.assertEqual(layer.forward(r), "native")

    def test_fc1_only_uses_gate_storage(self):
        r = torch.ones(7, 5376)
        y = pad256.gate_output(r)
        y.copy_(r)
        layer = NS(weight=NS(shape=(14336, 5376), dtype=r.dtype, t=Mock()), bias=None,
                   forward=Mock(return_value="native"), return_bias=True)
        pad256.wrap_fc1(layer)
        with (patch.object(pad256, "enabled", return_value=True),
                patch.object(torch, "mm", return_value=torch.ones(256, 3)) as mm):
            self.assertEqual(layer.forward(r), "native")
            full = y._h3_fc1_padded
            out, bias = layer.forward(y)
            self.assertEqual(tuple(out.shape), (7, 3))
            self.assertIsNone(bias)
            self.assertIs(mm.call_args.args[0], full)
            self.assertFalse(hasattr(y, "_h3_fc1_padded"))
            self.assertEqual(mm.call_args.args[0].data_ptr(), y.data_ptr())

    def test_shared_pack_tail(self):
        x = torch.ones(31, 2)
        packed = torch.zeros(100, 3)
        pad256.mm_tail(x, torch.ones(3, 2), packed[7:38], "qkv")
        self.assertFalse(packed[:7].any() or packed[38:].any())
        self.assertTrue((packed[7:38] == 2).all())
