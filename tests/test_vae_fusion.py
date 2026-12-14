"""CPU guards and opt-in parity for the released 24-block H3 decoder."""
import json
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import vae_fusion as fusion


class _ViT2dDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder = torch.nn.Linear(24, 1024, dtype=torch.bfloat16)


class Guards(unittest.TestCase):
    def test_graph_reuses_only_static_32_and_preserves_outputs(self):
        from contextlib import nullcontext

        npu = Mock()
        npu.current_stream.return_value.npu_stream = 11
        npu.graph.return_value = nullcontext()
        graph = npu.NPUGraph.return_value
        calls = []

        def native(x):
            calls.append(x.size(0))
            y = x + 1
            if len(calls) == 2:
                graph.replay.side_effect = lambda: y.copy_(x + 1)
            return y

        decode = fusion._graph_decode(native)
        x = torch.arange(32).view(32, 1)
        with patch.object(torch, "npu", npu, create=True):
            self.assertTrue(torch.equal(decode(x), x + 1))
            captured = decode(x + 10)
            replayed = decode(x + 20)
            self.assertTrue(torch.equal(captured, x + 11))
            self.assertTrue(torch.equal(replayed, x + 21))
            self.assertTrue(torch.equal(decode(x[:28]), x[:28] + 1))
            npu.current_stream.return_value.npu_stream = 12
            self.assertTrue(torch.equal(decode(x + 30), x + 31))
            self.assertEqual(calls, [32, 32, 28, 32])
            npu.NPUGraph.assert_called_once_with()
            self.assertEqual(graph.replay.call_count, 2)

    def test_graph_keeps_fusion_identity_and_native_fallback(self):
        for flag in ("0", "1"):
            native = Mock(return_value=object())
            decoder = SimpleNamespace(forward=native, _h3_fusion_ready=True)
            with patch.dict(os.environ, H3_VAE_GRAPH=flag, H3_VAE_FUSION="1",
                            H3_VAE_FULL_BATCH="1"), torch.inference_mode(), (
                    patch.object(fusion, "_graph_decode")) as make:
                fusion._install_tail_padding(decoder)
                self.assertIs(decoder.forward, decoder._h3_fused_forward)
                x = torch.empty(32, 24, 16, 16, dtype=torch.bfloat16)
                self.assertIs(decoder.forward(x), native.return_value)
                make.return_value.assert_not_called()
                self.assertEqual(make.call_count, int(flag))

    def test_disabled(self):
        with patch.dict(os.environ, H3_VAE_FUSION="0"), torch.no_grad():
            vae = Mock()
            fusion.install_vae_fusion(vae)
            self.assertEqual(vae._mock_children, {})

    def test_grad_enabled(self):
        with patch.dict(os.environ, H3_VAE_FUSION="1"), torch.enable_grad():
            vae = Mock()
            fusion.install_vae_fusion(vae)
            self.assertEqual(vae._mock_children, {})

    @torch.no_grad()
    def test_cpu_unchanged(self):
        decoder = _ViT2dDecoder()
        weight = decoder.x_embedder.weight
        with patch.dict(os.environ, H3_VAE_FUSION="1"):
            fusion.install_vae_fusion(SimpleNamespace(decoder=decoder))
        self.assertFalse(decoder._forward_pre_hooks)
        self.assertIs(decoder.x_embedder.weight, weight)
        self.assertFalse(hasattr(decoder, "_h3_vae_fusion"))

    @torch.no_grad()
    def test_block_fallback(self):
        native = Mock(return_value=object())
        norm = torch.nn.RMSNorm(1024)
        block = SimpleNamespace(norm1=norm, norm2=norm, forward=native)
        fusion._install_block(block)
        for shape, dtype in (((8, 256, 1024), torch.bfloat16), ((8, 261, 1024), torch.float32),
                             ((7, 261, 1024), torch.bfloat16), ((32, 260, 1024), torch.bfloat16),
                             ((32, 261, 512), torch.bfloat16)):
            x = torch.empty(shape, dtype=dtype)
            rope = (torch.empty(1, shape[1], 1, 32, dtype=dtype),) * 2
            self.assertIs(block.forward(x, rope), native.return_value)
            native.assert_called_once_with(x, rope)
            native.reset_mock()

    @torch.no_grad()
    @patch.dict(os.environ, H3_VAE_FUSION="1", H3_VAE_FULL_BATCH="0")
    def test_only_full_batch_fuses(self):
        self.assertEqual(fusion._BATCHES, (32,))
        w1 = Mock(side_effect=lambda t: torch.cat((t, t), dim=-1))
        norm = torch.nn.RMSNorm(2)
        block = SimpleNamespace(norm1=norm, norm2=norm, forward=Mock(), attn=None,
                                scale1=1, scale2=1, ff=SimpleNamespace(w1=w1, w2=lambda t: t))
        native = block.forward
        fusion._install_block(block)
        with patch.object(fusion, "_supported", side_effect=lambda x, rope: x.size(0) in fusion._BATCHES), (
                patch.object(fusion, "_rms", side_effect=lambda t, w: t)
        ), patch.object(fusion, "_attention", return_value=0):
            block.forward(torch.ones(32, 1, 2), None)
            self.assertEqual([call.args[0].size(0) for call in w1.call_args_list], [32])
            for size in (8, 4, 5, 28, 29):
                x = torch.ones(size, 1, 2)
                self.assertIs(block.forward(x, None), native.return_value)
                native.assert_called_once_with(x, None)
                native.reset_mock()
            w1.assert_called_once()

    @torch.no_grad()
    def test_projection_batch_modes(self):
        for flag, batches in (("0", (32,)), ("1", (8, 28, 29, 32))):
            with patch.dict(os.environ, H3_VAE_FUSION="1", H3_VAE_FULL_BATCH=flag):
                self.assertEqual(fusion._batches(), batches)
                for size in batches:
                    def project(width):
                        return Mock(side_effect=lambda x: x.new_zeros((*x.shape[:2], width)))
                    qkv, out, w1, w2 = map(project, (3072, 1024, 2048, 1024))
                    norm = torch.nn.RMSNorm(1024)
                    block = SimpleNamespace(forward=Mock(), norm1=norm, norm2=norm, scale1=1, scale2=1,
                                            attn=SimpleNamespace(to_qkv=qkv, to_out=out),
                                            ff=SimpleNamespace(w1=w1, w2=w2))
                    with patch.object(fusion, "_split8", wraps=fusion._split8) as split, (
                            patch.object(fusion, "_supported", return_value=True)
                    ), patch.object(fusion, "_rms", side_effect=lambda x, w: x), (
                            patch.object(fusion, "_qk_bnsd", create=True)
                    ), patch.object(fusion.F, "scaled_dot_product_attention", side_effect=lambda q, k, v: v):
                        fusion._install_block(block)
                        block.forward(torch.zeros(size, 1, 1024), (None, None))
                        self.assertEqual(split.call_count, 0 if flag == "1" else 3)
                        for layer in (qkv, out, w1, w2):
                            expected = [size] if flag == "1" or layer is w1 else [8] * 4
                            self.assertEqual([c.args[0].size(0) for c in layer.call_args_list], expected)

    def test_full32_and_split8(self):
        names = ("x_embedder", "attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2", "proj_out")
        self.assertEqual([n for n in names if n.endswith(fusion.EXACT_FULL32_SUFFIXES)],
                         ["x_embedder", "ff.w1", "proj_out"])
        for size, parts in ((8, [8]), (28, [8, 8, 8, 4]), (29, [8, 8, 8, 5]), (32, [8] * 4)):
            x = torch.arange(size).view(size, 1, 1)
            linear = Mock(side_effect=lambda t: t + 1)
            self.assertTrue(torch.equal(fusion._split8(linear, x), x + 1))
            self.assertEqual([call.args[0].size(0) for call in linear.call_args_list], parts)


if os.getenv("R3_VAE_NPU_PARITY") == "1":
    class DecoderParity(unittest.TestCase):
        @torch.inference_mode()
        def test_full_decoder(self):
            import torch_npu
            from safetensors import safe_open

            torch.npu.set_device(0)
            torch.npu.config.allow_internal_format = True
            torch.npu.reset_peak_memory_stats()
            self.addCleanup(lambda: print(
                f"HBM_peak_allocated_bytes={torch.npu.max_memory_allocated()} "
                f"HBM_peak_reserved_bytes={torch.npu.max_memory_reserved()}", flush=True))
            root = Path("/workspace/MiniMax-H3-Image/vae")
            source = Path(os.getenv("OMNI_SOURCE", "/vllm-workspace/vllm-omni"))
            upstream = runpy.run_path(str(source / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"))
            config = json.loads((root / "config.json").read_text())
            decoder = upstream["_ViT2dDecoder"](config["vit_decoder_kwargs"], in_channels=config["latent_channels"])
            with safe_open(str(root / "diffusion_pytorch_model.safetensors"), framework="pt") as state:
                decoder.load_state_dict({k.removeprefix("decoder."): state.get_tensor(k)
                                         for k in state.keys() if k.startswith("decoder.")}, strict=True)
            decoder.eval().to(device="npu:0", dtype=torch.bfloat16)
            decoder.pos_embed.restore_fp32_inv_freq()
            torch.npu.manual_seed(42)
            x = torch.randn(32, 24, 16, 16, device="npu:0", dtype=torch.bfloat16)

            def timed(fn):
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(7):
                    fn()
                end.record()
                end.synchronize()
                return start.elapsed_time(end)

            # Production v0.8 runs the unmodified decoder on eight tiles at a time.
            def native():
                return torch.cat([decoder(part) for part in x.split(8)])

            with torch.autocast("npu", dtype=torch.bfloat16):
                expected = native()
                native_ms = timed(native)
            with patch.dict(os.environ, H3_VAE_FUSION="1"), torch.autocast("npu", dtype=torch.bfloat16):
                vae = SimpleNamespace(decoder=decoder)
                fusion.install_vae_fusion(vae)
                fusion.install_vae_fusion(vae)
                actual = decoder(x)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, expected.dtype)
                delta = (actual.float() - expected.float()).abs()
                peak = delta.max().item()
                count = int((delta != 0).sum(dtype=torch.int32).item())
                print(f"VAE_PARITY_MAX_DIFF={peak} max_abs_diff={peak} nonzero_diff_count={count}", flush=True)
                self.assertEqual((peak, count), (0.0, 0))
                self.assertTrue(torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16)))
                self.assertEqual(sum(torch_npu.get_npu_format(m.weight) == 29 for m in decoder.modules()
                                     if isinstance(m, torch.nn.Linear)), 98)
                self.assertTrue(all("forward" in b.__dict__ for b in decoder.transformer_blocks))
                fused_ms = timed(lambda: decoder(x))
                print(f"7x32 tiles native_4x8_ms={native_ms:.6f} fused_ms={fused_ms:.6f} "
                      f"speedup_ms_per_image={native_ms - fused_ms:.6f}", flush=True)


class TestVaeRmsNorm(unittest.TestCase):
    def test_default_uses_original_bf16_weights(self):
        with patch.dict(os.environ):
            os.environ.pop("H3_VAE_RMS_NORM", None)
            block = self.make_block()
            op = Mock(side_effect=lambda x, w, epsilon: (x, None))
            with patch.dict(sys.modules, torch_npu=SimpleNamespace(npu_rms_norm=op)):
                self.run_block(block)
            self.assertEqual(op.call_count, 2)
            for call, norm in zip(op.call_args_list, (block.norm1, block.norm2)):
                self.assertIs(call.args[1], norm.weight)
                self.assertEqual(call.kwargs["epsilon"], fusion._EPS)

    @patch.dict(os.environ, H3_VAE_RMS_NORM="0")
    def test_opt_out_keeps_fp32_triton_weights(self):
        block = self.make_block()
        with patch.object(fusion, "_rms", side_effect=lambda x, w: x) as op:
            self.run_block(block)
        self.assertEqual(op.call_count, 2)
        for call in op.call_args_list:
            self.assertEqual(call.args[1].dtype, torch.float32)

    def make_block(self):
        norm = lambda: torch.nn.RMSNorm(2, dtype=torch.bfloat16)
        ff = SimpleNamespace(w1=lambda x: torch.cat((x, x), -1), w2=lambda x: x)
        return SimpleNamespace(norm1=norm(), norm2=norm(), forward=Mock(),
                               attn=None, scale1=1, scale2=1, ff=ff)

    @torch.no_grad()
    def run_block(self, block):
        fusion._install_block(block)
        with patch.object(fusion, "_supported", return_value=True), patch.object(
                fusion, "_attention", return_value=0):
            block.forward(torch.ones(1, 1, 2, dtype=torch.bfloat16), None)


if __name__ == "__main__":
    unittest.main()
