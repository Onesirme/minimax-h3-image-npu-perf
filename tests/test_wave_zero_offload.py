"""CPU contracts for zero-offload waves, AdaLN and per-document QKV packing."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import block_chain
import dit_io
import image_wave
from dit_placement import StepTable

MINIMAX_H3_LASER_INPUT_SCALE = 256


class Linear(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class Rows(NS):
    def __len__(self):
        return self.shape[0]


class WaveZeroOffload(unittest.TestCase):
    @torch.inference_mode()
    def test_step_table(self):
        layers = {str(n): Linear(4, n * 3 * 8, dtype=torch.bfloat16) for n in (2, 6)}
        cache = NS(max_bytes=8192, _signature=lambda m: tuple(p._version for p in m.parameters()),
                   _numerical_settings=lambda device: device)
        table = StepTable(layers, cache, lambda x: x.numpy().tobytes(), lambda hit, device: hit)
        grid = torch.tensor([[1., -2., .5, 0.], [2., 1., .25, -1.]])
        for row in grid.split(1):
            table.prepare(row)
        size = table.used
        for batch in (2, 3, 5):
            for ids in ([0] * batch, [1, 0, 1, 0, 1][:batch]):
                x = grid[ids]
                table.prepare(x)
                for name, layer in layers.items():
                    value = table.project(name, layer, x, None)
                    native = layer(torch.nn.functional.silu(x).bfloat16())[0]
                    self.assertEqual(value.dtype, native.dtype)
                    self.assertEqual(value.shape, native.shape)
                    diff = (value.float() - native.float()).abs().max().item()
                    print(f"StepTable B={batch} ratio={name} max_abs_diff={diff}")
                    self.assertEqual(diff, 0.0)
                    for actual, expected in zip(value.view(batch * 3, -1).chunk(int(name), -1),
                                                native.view(batch * 3, -1).chunk(int(name), -1)):
                        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual((table.hits, table.misses, table.used), (6, 2, size))
        mixed = torch.cat((grid, torch.zeros(1, 4)))
        table.prepare(mixed)
        self.assertEqual(table.misses, 3)
        self.assertTrue(torch.equal(table.current["6"], layers["6"](torch.nn.functional.silu(mixed).bfloat16())[0]))

    @torch.no_grad()
    def test_wave3_gate_warmup(self):
        from tp_overlap import warm_wave3_gate

        r = torch.randn(16528, 2)
        before = r.clone()
        gate = Mock()
        args = (r, None, None, None, None, torch.arange(len(r)), 1e-6)
        with patch.dict(sys.modules, gate_pad=NS(padded_norm_into=gate)):
            self.assertTrue(warm_wave3_gate(args, 4))
        self.assertEqual([len(call.args[0]) for call in gate.call_args_list], [12544, 11952])
        for call in gate.call_args_list:
            self.assertEqual(len(call.args[6]), len(call.args[0]))
            for out in call.args[-2:]:
                self.assertNotEqual(out.data_ptr(), r.data_ptr())
        self.assertTrue(torch.equal(r, before))

    @torch.no_grad()
    def test_gate_and_pipeline_bounds(self):
        dev = NS(type="npu")
        layer = NS(weight=NS(shape=(10752, 5376), dtype=torch.bfloat16), bias=None,
                   gather_output=False, quant_method=object())
        attn = NS(_project_qkv=Mock(), qkv_proj=layer, q_norm=NS(variance_epsilon=1e-6, weight=None),
                  k_norm=NS(weight=None))
        dit_io.wrap_project(attn, Mock(), Mock(), stream=object())
        modules = {"vllm.model_executor.layers.linear": NS(UnquantizedLinearMethod=object),
                   "torch_npu": NS(), "dit_rope": NS(rotate_into=Mock())}
        with patch.dict(sys.modules, modules), patch.object(dit_io, "pipelined_qkv") as pipe:
            for n in (16383, 16384, 33056, 49584, 65535, 65536, 66112, 82640, 98304, 98305):
                x = Rows(ndim=2, device=dev, shape=(n, 5376), dtype=torch.bfloat16, is_contiguous=lambda: True)
                table = NS(shape=(n, 96), device=dev, dtype=x.dtype, is_contiguous=lambda: True)
                self.assertEqual(dit_io.local_projection(layer, x), n <= 98304)
                self.assertEqual(block_chain.can_gate(x), 16384 <= n <= 98304)
                pipe.reset_mock()
                attn._project_qkv(x, table)
                self.assertEqual(pipe.called, 16384 <= n <= 98304)

    @torch.no_grad()
    def test_per_image_pack_scope(self):
        env = dict(H3_QKV_PACK_FUSE="1", H3_QKV_PIPE="1", H3_DIT_ROPE="1",
                   H3_LASER_IO="1", MINDIE_SD_FA_TYPE="ascend_laser_attention")
        impl = NS(_resolve_packed_seq_npu=Mock(return_value=([1], [1])))
        observed = []

        def native(self, q, k, v, **kw):
            scope = dit_io._pack_scope.get()
            observed.append((len(q), scope.used, kw["cu_seqlens"].tolist()))
            self.assertEqual(scope.used, kw["max_seqlen"])
            return q

        def forward(x, **kw):
            return image_wave.isolated_attention(native)(self, x, x, x, **kw)

        attn = NS(forward=forward, attention=NS(use_ring=False, effective_attention=lambda: (impl,)))
        dit_io.wrap_pack_forward(attn, impl, 0)
        for batch in (2, 3, 5):
            observed.clear()
            branches = [NS(text_len=120-i, seq_len=16528, used_len=16504-i) for i in range(batch)]
            marker = image_wave._layout.set(image_wave.documents(branches, "cpu"))
            try:
                x = torch.arange(16528 * batch).view(-1, 1)
                with patch.dict(os.environ, env):
                    y = attn.forward(x, num_requests=batch, packed_total=len(x), max_seqlen=16504,
                                     cu_seqlens=torch.tensor([0, len(x)]))
                self.assertTrue(torch.equal(y, x))
                self.assertEqual(observed, [(b.seq_len, b.used_len, [0, b.used_len, b.seq_len]) for b in branches])
                self.assertIsNone(dit_io._pack_scope.get())
            finally:
                image_wave._layout.reset(marker)

    def test_text_positions_three(self):
        class Model:
            def embed_tokens(self, ids):
                return ids[:, :, None].float()

            def __call__(self, x, pos):
                assert pos.shape == (3, 3, 4)
                return x.cumsum(1)

        enc = NS(image_token_id=90, video_token_id=91, text_model=Model(), load_to_device=Mock())
        pipe = NS(device="cpu", tokenizer=None, text_encoder_tp_size=2, text_encoder=enc,
                  _uses_manual_component_offload=lambda e: False)
        image = NS(minimax_h3_image_presentation=lambda _, prompt, **kw: (torch.tensor(prompt), None, len(prompt)),
                   _broadcast_tensor=lambda x, **kw: x)
        parsed = [{"prompt": p} for p in ([1, 2], [2, 3, 4, 5], [6])]
        states = image_wave.text_pair(pipe, parsed, image)
        self.assertEqual([s.flatten().tolist() for s, _ in states], [[1, 3], [2, 5, 9, 14], [6]])
        enc.load_to_device.assert_called_once()

    def test_document_isolation(self):
        def native(_, q, k, v, *, packed_total, max_seqlen, cu_seqlens):
            self.assertEqual(len(q), packed_total)
            self.assertEqual(cu_seqlens[1].item(), max_seqlen)
            return q + v[:max_seqlen].sum()

        attention = image_wave.isolated_attention(native)
        for batch in (2, 3, 5):
            branches = [NS(text_len=3+i, seq_len=12+i, used_len=10+i) for i in range(batch)]
            plans = image_wave.documents(branches, "cpu")
            marker = image_wave._layout.set(plans)
            try:
                for total, spans in plans.items():
                    x = torch.arange(total).view(-1, 1)
                    base = attention(None, x, x, x, num_requests=batch)
                    for start, end, _, _ in spans:
                        changed = x.clone()
                        changed[start:end] += 1000
                        out = attention(None, changed, changed, changed, num_requests=batch)
                        self.assertTrue(torch.equal(out[:start], base[:start]))
                        self.assertTrue(torch.equal(out[end:], base[end:]))
                        self.assertFalse(torch.equal(out[start:end], base[start:end]))
            finally:
                image_wave._layout.reset(marker)
