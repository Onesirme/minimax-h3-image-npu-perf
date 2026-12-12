"""Simulate compute and H2D streams, asserting reuse and cleanup dependencies."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import encoder_prefetch as pf


class PrefetchTest(unittest.TestCase):
    def streams(self):
        log = []
        compute = NS(wait_stream=lambda _: log.append("drain"),
                     wait_event=lambda e: log.append(("use", e.index)))
        dma = NS(wait_stream=lambda _: log.append("guard"))
        class Event:
            def record(self):
                self.index = log.count("queued")
                log.append("queued")
        npu = NS(Event=Event, stream=lambda _: nullcontext(), current_stream=lambda _: compute,
                 Stream=lambda device: dma)
        return npu, dma, log

    def layers(self, n):
        return [NS(packed=(torch.full((8+i,), float(i)), [("weight", 1, 7, (2, 3))])) for i in range(n)]

    def test_ten_layers_two_storages(self):
        npu, dma, log = self.streams()
        blocks = self.layers(10)
        state = pf.TwoSlots(blocks, dma)
        pointers = []
        with patch.object(torch, "npu", npu, create=True):
            for i, block in enumerate(blocks):
                weight = state.take(block, "cpu")["weight"]
                pointers.append(weight.data_ptr())
                self.assertTrue(torch.equal(weight, torch.full((2,3), float(i))))
                log.append(("compute",i))
            state.finish()
        self.assertEqual(len(set(pointers)), 2)
        self.assertEqual(pointers[:2]*5, pointers)
        self.assertEqual(log[:4], ["guard","queued","queued",("use",0)])
        self.assertEqual(log.count("guard"), 9)
        self.assertEqual(log.count("queued"), 10)
        self.assertEqual(log[-1], "drain")
        for i in range(8):
            self.assertEqual(log[log.index(("compute", i))+1], "guard")
        self.assertIsNone(pf.take_if_active(blocks[0], "cpu"))

    def test_cleanup_on_exception(self):
        npu, _, log = self.streams()
        layers = self.layers(2)
        def partial():
            pf.take_if_active(layers[0], "cpu")
            raise RuntimeError("interrupted")
        model = NS(layers=layers, forward=partial)
        with patch.object(torch, "npu", npu, create=True), patch.object(torch.Tensor, "is_pinned", return_value=True):
            pf.enable_prefetch(model, 2, "cpu")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                model.forward()
        self.assertIsNone(pf.take_if_active(layers[0], "cpu"))
        self.assertEqual(log[-1], "drain")

    def test_pageable_fallback(self):
        original = lambda: "unchanged"
        model = NS(layers=self.layers(2), forward=original)
        with patch.object(torch.Tensor, "is_pinned", return_value=False):
            pf.enable_prefetch(model, 2, "cpu")
        self.assertIs(model.forward, original)
