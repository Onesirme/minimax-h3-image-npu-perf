import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import dit_io as io

MINIMAX_H3_LASER_INPUT_SCALE = 256


class PackScopeTest(unittest.TestCase):
    def setUp(self):
        env = dict(H3_QKV_PACK_FUSE="1", H3_QKV_PIPE="1", H3_DIT_ROPE="1",
                   H3_LASER_IO="1", MINDIE_SD_FA_TYPE="ascend_laser_attention")
        flags = patch.dict(os.environ, env)
        flags.start()
        self.addCleanup(flags.stop)
        self.impl = NS(_resolve_packed_seq_npu=Mock(return_value=([16504], [16504])),
                       _forward_prefix_kv_slice_npu=Mock(), softmax_scale=0.1)
        self.action = io._pack_scope.get

        def forward(x, **kw):
            return self.action()

        self.attn = NS(forward=forward, vdn=None, attention=NS(
            use_ring=False, effective_attention=lambda: (self.impl,)))
        io.wrap_pack_forward(self.attn, self.impl, 2)
        self.kw = dict(max_seqlen=16504, cu_seqlens=torch.empty(3), reference_kv_layer_index=2)
        self.x = torch.empty(16528, 5376, device="meta")

    def test_pack_waits_for_side(self):
        from contextlib import nullcontext

        main, side = Mock(), Mock()
        npu = NS(current_stream=lambda _: main, stream=lambda _: nullcontext())
        x = torch.ones(2, 2)
        with patch.object(torch, "npu", npu, create=True), patch.dict(
                sys.modules, dit_rope=NS(rotate_pack_into=Mock()), laser_io=NS(pack_v_chunk=Mock())):
            io.pipelined_qkv_pack(x, torch.ones(10752, 2), None, None, None, lambda t, w: t, side, 2)
        main.wait_stream.assert_called_once_with(side)

    @torch.no_grad()
    def test_reset(self):
        self.assertIs(self.attn.forward(self.x, **self.kw).impl, self.impl)
        self.assertIsNone(io._pack_scope.get())
        self.action = Mock(side_effect=RuntimeError("forward failed"))
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            self.attn.forward(self.x, **self.kw)
        self.assertIsNone(io._pack_scope.get())

    @torch.no_grad()
    def test_fallback(self):
        self.assertIsNone(self.attn.forward(self.x[:100], **self.kw))
        for kw in (dict(vdn_window=1), dict(reference_kv_state=1),
                   dict(reference_kv_layer_index=3), dict(attn_metadata=1)):
            self.assertIsNone(self.attn.forward(self.x, **(self.kw | kw)))
        with patch.object(self.attn, "vdn", object()):
            self.assertIsNone(self.attn.forward(self.x, **self.kw))
        with patch.dict(os.environ, H3_QKV_PACK_FUSE="0"):
            self.assertIsNone(self.attn.forward(self.x, **self.kw))

    @torch.no_grad()
    def test_consume_once(self):
        laser, pre = Mock(), Mock()
        io.wrap_laser(self.impl, laser, Mock())
        q = NS(shape=(1, 16528, 28, 128))

        def consume():
            scope = io._pack_scope.get()
            scope.packed = (1, 2, 3, 16528, 16504)
            scope.restore = Mock(return_value=(q, q))
            for _ in range(2):
                self.impl._forward_prefix_kv_slice_npu(q, q, q, {})
                self.assertIsNone(scope.packed)

        self.action = consume
        with patch.dict(sys.modules, laser_io=NS(laser_prepacked=pre)), \
                patch.object(io, "supports_laser", return_value=True):
            self.attn.forward(self.x, **self.kw)
        pre.assert_called_once_with(1, 2, 3, 16528, 16504, 0.1)
        laser.assert_called_once_with(q, q, q, 16504, 0.1)


if os.getenv("R7_NPU_PARITY") == "1":
    class NPUParity(unittest.TestCase):
        @torch.inference_mode()
        def test_parity(self):
            import torch_npu
            import laser_io
            from dit_rope import rotate_into

            torch.npu.set_device(0)
            torch.npu.config.allow_internal_format = True
            torch.manual_seed(42)
            torch.npu.reset_peak_memory_stats()
            total, used, scale = 16528, 16504, 128 ** -0.5

            def rand(*shape):
                return torch.randn(shape, dtype=torch.bfloat16, device="npu:0")

            def norm(x, w):
                return torch_npu.npu_rms_norm(x, w, epsilon=1e-6)[0]

            x = rand(total, 5376)
            weight = torch_npu.npu_format_cast(rand(10752, 5376), 29)
            angle = rand(total, 48).float()
            table = torch.cat((angle.cos(), angle.sin()), 1).bfloat16()
            args = (x, weight, table, rand(128), rand(128), norm, torch.npu.Stream())
            q, k, v, _, _ = io.pipelined_qkv(*args, rotate_into)
            baseline = laser_io.laser(q[None], k[None], v[None], used, scale)
            heads, _ = io.pipelined_qkv_pack(*args, used)
            actual = laser_io.laser_prepacked(*heads, total, used, scale)
            diff = (actual.float() - baseline.float()).abs()
            maximum = diff.max().item()
            nonzero = (diff != 0).sum().item()
            print(f"PARITY_MAX_DIFF={maximum} nonzero={nonzero} "
                  f"HBM_PEAK_BYTES={torch.npu.max_memory_allocated()}", flush=True)
            self.assertEqual((maximum, nonzero), (0.0, 0))
