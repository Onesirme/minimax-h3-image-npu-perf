"""Boundary checks without loading Triton or requiring NPU hardware."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from dit_io import supports_laser, wrap_laser, wrap_project


def fake_tensor(device, tokens=16528, stride=3584):
    strides = (tokens * stride, stride, 128, 1)
    return NS(
        ndim=4,
        shape=(1, tokens, 28, 128),
        device=device,
        dtype=torch.bfloat16,
        stride=lambda i=None: strides if i is None else strides[i],
    )


class DiTIOTest(unittest.TestCase):
    @torch.inference_mode()
    def test_laser_contract(self):
        dev = NS(type="npu")
        q, v = fake_tensor(dev), fake_tensor(dev, stride=10752)
        extra = {"laser_input_scale": 256}
        self.assertTrue(supports_laser(q, q, v, extra))
        self.assertFalse(supports_laser(q, q, v, {}))
        self.assertFalse(supports_laser(q, q, v, {"laser_input_scale": 128}))
        for x in (fake_tensor(dev, 50), fake_tensor(dev, 70000), fake_tensor(dev, stride=12000)):
            self.assertFalse(supports_laser(x, x, x, extra))
        self.assertFalse(supports_laser(q, q, fake_tensor(dev, 16512), extra))
        v.dtype = torch.float16
        self.assertFalse(supports_laser(q, q, v, extra))

    @torch.inference_mode()
    def test_real_prefix_and_fallback(self):
        dev = NS(type="npu")
        q, k, v = (fake_tensor(dev) for _ in range(3))
        meta = {"laser_input_scale": 256}
        impl = NS(
            softmax_scale=128**-0.5,
            _forward_prefix_kv_slice_npu=Mock(return_value="original"),
            _resolve_packed_seq_npu=Mock(return_value=([16512, 16528], [16512, 16528])),
        )
        op = Mock(return_value="packed")
        wrap_laser(impl, op, Mock())
        run = impl._forward_prefix_kv_slice_npu
        self.assertEqual(run(q, k, v, meta), "packed")
        op.assert_called_once_with(q, k, v, 16512, impl.softmax_scale)
        impl._resolve_packed_seq_npu.return_value = None
        self.assertEqual(run(q, k, v, meta), "original")
        self.assertEqual(run(q, k, v, {}), "original")
        self.assertEqual(op.call_count, 1)

    def test_original_projection_for_cpu(self):
        attention = NS(_project_qkv=Mock(return_value="normal"))
        wrap_project(attention, Mock(), Mock())
        x = torch.ones(3, 8)
        self.assertEqual(attention._project_qkv(x, None), "normal")
