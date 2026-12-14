"""CPU-only tests for the optional native dispatch."""
from ctypes import c_float
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import ascendc_runtime as rt


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.aiv.return_value = 40
        self.stream = SimpleNamespace(npu_stream=12345)
        self.current = Mock(return_value=self.stream)
        for ctx in (patch.dict(os.environ, H3_ASCENDC="1"),
                    patch.object(rt, "_lib", self.lib), patch.object(rt, "_active", set()),
                    patch.object(rt, "_error", None),
                    patch.object(torch, "npu", SimpleNamespace(current_stream=self.current), create=True)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def tensors(self, count):
        device = SimpleNamespace(type="npu")
        ts = tuple(Mock(device=device, dtype=torch.bfloat16) for _ in range(count))
        for i, t in enumerate(ts):
            t.data_ptr.return_value = 1000 + i
            t.is_contiguous.return_value = True
            t.stride.side_effect = (32256, 1).__getitem__
        return ts

    def test_defaults(self):
        for op in ("GATE", "UNPACK", "PACK"):
            os.environ.pop("H3_ASCENDC_" + op, None)
        self.assertFalse(rt.run("gate", ()))
        self.assertFalse(rt.run("unpack", ()))
        os.environ["H3_ASCENDC_PACK"] = "0"
        self.assertFalse(rt.run("pack", ()))
        self.current.assert_not_called()

    def test_disabled(self):
        os.environ["H3_ASCENDC_GATE"] = "1"
        os.environ["H3_ASCENDC"] = "0"
        self.assertFalse(rt.run("gate", ()))
        self.current.assert_not_called()

    def test_missing_compiler(self):
        with patch.object(rt, "_lib", None), patch.object(rt.os, "access", return_value=False):
            self.assertIsNone(rt.load(build=True))
            self.assertEqual(os.environ["H3_ASCENDC"], "0")

    def test_gate_side_stream_and_index_widths(self):
        os.environ["H3_ASCENDC_GATE"] = "1"
        ts = self.tensors(9)
        for j in (1, 4, 5):
            ts[j].is_contiguous.return_value = False
        for dtype, step, rows in ((torch.int32, 1, 4132), (torch.int64, 2, 98304)):
            ts[6].dtype = dtype
            self.assertTrue(rt.run("gate", ts, rows, step, 0))
            args = self.lib.queued_gate.call_args.args
            self.assertEqual(args[:2], (40, ts))
            self.assertEqual(args[-6:], (rows, step, 0, 32256, 32256, 32256))

    def test_pack_passes_tensor_owners_to_queue(self):
        ts = self.tensors(7)
        ts[-1].dtype = torch.float16
        for start in (0, 4352):
            args = (start, 4352, 16528, 16504, 16640)
            eps = c_float(1e-6)
            self.assertTrue(rt.run("pack", ts, *args, eps))
            self.lib.queued_pack.assert_called_with(40, ts, *args, eps.value)
        self.current.assert_not_called()
        self.lib.pack.assert_not_called()
        for t in ts:
            t.data_ptr.assert_not_called()

    def test_queued_unpack(self):
        os.environ["H3_ASCENDC_UNPACK"] = "1"
        ts = self.tensors(2)
        self.assertTrue(rt.run("unpack", ts, 16528, 16640))
        self.lib.queued_unpack.assert_called_once_with(40, ts, 16528, 16640)
        self.lib.unpack.assert_not_called()

    def test_ineligible_inputs(self):
        os.environ["H3_ASCENDC_GATE"] = "1"
        ts = self.tensors(9)
        self.assertFalse(rt.run("gate", ts))
        ts[6].dtype = torch.int64
        ts[0].is_contiguous.return_value = False
        self.assertFalse(rt.run("gate", ts))
        ts[0].is_contiguous.return_value = True
        ts[4].stride.side_effect = (10752, 2).__getitem__
        self.assertFalse(rt.run("gate", ts))
        self.assertFalse(rt.run("pack", self.tensors(7)))
        self.current.assert_not_called()

    def test_gate_p2p_default_and_index_widths(self):
        os.environ.pop("H3_ASCENDC_GATE_P2P", None)
        ts = self.tensors(10)
        for j in (1, 5, 6):
            ts[j].is_contiguous.return_value = False
        for dtype, step, rows in ((torch.int32, 1, 12544), (torch.int64, 2, 49664)):
            ts[7].dtype = dtype
            self.assertTrue(rt.run("gate_p2p", ts, rows, step, 1e-6))
            args = self.lib.queued_gate_p2p.call_args.args
            self.assertEqual(args[:2], (40, ts))
            self.assertEqual(args[-6:], (rows, step, 1e-6, 32256, 32256, 32256))
        self.assertTrue(rt.run("gate_p2p", ts, 12544, 2, 1e-6, cores=12))
        self.assertEqual(self.lib.queued_gate_p2p.call_args.args[0], 12)
        os.environ["H3_ASCENDC_GATE_P2P"] = "0"
        self.assertFalse(rt.run("gate_p2p", ts, 12544, 1, 1e-6))
