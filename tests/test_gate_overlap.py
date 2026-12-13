import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import block_chain
from tp_overlap import consumer


class GateOverlap(unittest.TestCase):
    @torch.no_grad()
    def run_case(self, flag, vdn, dtype=torch.bfloat16):
        def attn(x, **kw):
            self.assertIsNone(consumer.get())
            return x + 2

        attn.vdn = vdn
        n = NS(weight=torch.ones(1), variance_epsilon=1e-5)
        block = NS(attn=attn, norm1=n, norm2=n, layer_index=0,
                   forward=lambda x, **kw: x, mlp=lambda h: h * 2,
                   adaln_proj=lambda t: (1,) * 6)
        model = NS(blocks=[block], forward=lambda x: block.forward(x, t_emb=None, combined_indices=None))
        ops = NS(indexed_gate=lambda x, g, h, i: x + h,
                 rms_norm_indexed_scale_shift=lambda x, *args: x,
                 indexed_gate_rms_norm_scale_shift=lambda x, g, h, *args: (x + h, h))
        env = dict(H3_CHAIN='1', H3_GATE_PAD='1', H3_REDUCE_CHUNKS='4', H3_GATE_OVERLAP=flag)
        with patch.dict(os.environ, env), patch.dict(sys.modules, gate_pad=NS(padded_norm=None)), \
                patch.object(torch, 'npu', NS(Stream=object), create=True), \
                patch.object(block_chain, 'can_gate', return_value=True), \
                patch.object(block_chain, 'gate_impl', side_effect=lambda native, opt: native):
            block_chain.install_chain(model, ops)
            return model.forward(x=torch.tensor(2.0, dtype=dtype))

    def test_project_gated_waits_for_side(self):
        from contextlib import nullcontext
        from tp_overlap import project_gated

        main, side = Mock(), Mock()
        npu = NS(current_stream=lambda: main, stream=lambda _: nullcontext())
        x = torch.ones(2, 2)
        args = (x, None, None, None, None, torch.arange(2), 1e-5)
        with patch.object(torch, "npu", npu, create=True), patch.dict(
                sys.modules, gate_pad=NS(padded_norm_into=Mock())):
            project_gated(x, x, Mock(), 2, args, side)
        main.wait_stream.assert_called_once_with(side)

    def test_vdn_fallback(self):
        self.assertEqual(self.run_case('1', object()).item(), 14)

    def test_disabled_parity(self):
        self.assertEqual(self.run_case('0', None).item(), 14)

    def test_non_bfloat16_fallback(self):
        for dtype in (torch.int64, torch.float32):
            with self.subTest(dtype=dtype):
                result = self.run_case('1', None, dtype)
                self.assertEqual(result.dtype, dtype)
                self.assertEqual(result.item(), 2)

    # Run explicitly under the exclusive bench lock, outside CPU discovery.
    @unittest.skipUnless(os.getenv('R3_NPU_SLICE') == '1', 'exclusive NPU gate')
    def check_npu_slices(self):
        import torch_npu
        from gate_pad import padded_norm, padded_norm_into

        torch.npu.set_device(0)
        def rand(m):
            return torch.randn(m, 5376, device='npu', dtype=torch.bfloat16)
        r, b = rand(16528), rand(16528)
        g, shift, scale = rand(3), rand(3), rand(3)
        w = rand(1)[0]
        idx = torch.arange(len(r), device='npu', dtype=torch.int32) % 3
        ref = padded_norm(r, g, b, w, shift, scale, idx, 1e-5)
        o, y = torch.empty_like(r), torch.empty_like(r)
        for start in range(0, len(r), 4352):
            sl = slice(start, start + 4352)
            padded_norm_into(r[sl], g, b[sl], w, shift, scale, idx[sl], 1e-5, o[sl], y[sl])
        self.assertTrue(torch.equal(o, ref[0]))
        self.assertTrue(torch.equal(y, ref[1]))


if __name__ == '__main__':
    unittest.main()


    def test_project_gated_p2p_waits_for_side(self):
        from tp_overlap import p2p_chunks, project_gated_p2p

        self.assertEqual(p2p_chunks(16528), 2)
        self.assertEqual(p2p_chunks(33280), 3)
        self.assertEqual(p2p_chunks(49664), 6)
        x = torch.zeros(512, 4)
        idx = torch.zeros(512, dtype=torch.int32)
        args = (x, x[:1], x[0], x[:1], x[:1], idx, 1e-6)
        main, side, wk = Mock(), Mock(), Mock()
        side.__enter__ = Mock(return_value=side)
        side.__exit__ = Mock(return_value=False)
        swap = Mock(return_value=[wk])
        scratch = {}
        with patch.object(torch, "npu", NS(current_stream=lambda: main, stream=lambda s: s), create=True),                 patch.dict(sys.modules, gate_pad=NS(p2p_gate_into=Mock())):
            project_gated_p2p(x, x[:4], swap, 2, args, side, scratch)
            project_gated_p2p(x, x[:4], swap, 2, args, side, scratch)
        self.assertEqual(swap.call_count, 4)
        self.assertEqual(wk.wait.call_count, 4)
        self.assertEqual(side.wait_stream.call_count, 2)
        self.assertEqual(main.wait_stream.call_count, 2)
