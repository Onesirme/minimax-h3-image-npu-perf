"""CPU regressions for the opt-in VAE linear shape preservation path."""
import ast
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugin"))
import vae_split
from dual_die import tp2_tiles


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder = nn.Linear(24, 2, bias=False)
        self.transformer_blocks = nn.ModuleList()
        for _ in range(24):
            block = nn.Module()
            block.attn, block.ff = nn.Module(), nn.Module()
            block.attn.to_qkv = nn.Linear(2, 2, bias=False)
            block.attn.to_out = nn.Linear(2, 2, bias=False)
            block.ff.w1, block.ff.w2 = nn.Linear(2, 4, bias=False), nn.Linear(2, 2, bias=False)
            self.transformer_blocks.append(block)
        self.proj_out = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    layer.weight.zero_()
                    if layer.out_features == 4:
                        layer.weight[0, 0] = layer.weight[2, 1] = 1
                    else:
                        for row in range(min(layer.in_features, layer.out_features)):
                            layer.weight[row, row] = 1
            self.proj_out.weight[:, 0] = 1

    def forward(self, x):
        batch = x.shape[0]
        hidden = self.x_embedder(x.flatten(2).transpose(1, 2))
        hidden = torch.cat([hidden, hidden.new_zeros(batch, 5, 2)], dim=1)
        for block in self.transformer_blocks:
            hidden = block.attn.to_out(block.attn.to_qkv(hidden))
            hidden = block.ff.w2(block.ff.w1(hidden)[..., ::2])
        return self.proj_out(hidden)[:, :256].transpose(1, 2).reshape(batch, 3, 16, 16)


class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_quant_conv = nn.Conv2d(24, 24, 1, bias=False)
        self.decoder = TinyDecoder()
        with torch.no_grad():
            self.post_quant_conv.weight.zero_()
            self.post_quant_conv.weight[:, :, 0, 0].copy_(torch.eye(24))
        self.to(dtype=torch.bfloat16).eval()
        self.seen = []

    def _decode_tile(self, z):
        self.seen.append(z.shape[0])
        return self.decoder(self.post_quant_conv(z.squeeze(2).to(torch.bfloat16))).unsqueeze(2).float()


def linears(owner):
    return {name: module for name, module in owner.decoder.named_modules() if type(module) is nn.Linear}


class SplitVAE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.owner = TinyVAE()
        self.layers = linears(self.owner)
        self.z = torch.arange(32).float().view(32, 1, 1, 1, 1).expand(32, 24, 1, 16, 16)

    def request(self):
        return vae_split._Request(self.owner, self.owner._decode_tile, self.layers)

    def test_numbers_shapes_tail_layout_and_restoration(self):
        pointers = [(id(p), p.data_ptr(), p.dtype) for p in self.owner.parameters()]
        observed = {}
        for name, module in self.layers.items():
            original = module.forward
            def spy(x, key=name, fn=original):
                observed.setdefault(key, []).append((x.shape[0], x.stride()))
                return fn(x)
            module.forward = spy
        saved = {name: module.forward for name, module in self.layers.items()}
        with torch.inference_mode():
            for count in (32, 29, 28):
                expected = torch.cat([self.owner._decode_tile(part) for part in self.z[:count].split(8)])
                observed.clear()
                request = self.request()
                request.install()
                try:
                    actual = request.decode(self.z[:count])
                finally:
                    request.restore()
                self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)))
                self.assertEqual(set(request.calls.values()), {1 if count == 32 else 0})
                self.assertEqual(request.chunks, 392 if count == 32 else 0)
                self.assertFalse(request.fallback)
                for name, calls in observed.items():
                    self.assertEqual([n for n, _ in calls], [8, 8, 8, count - 24], name)
                    if name.endswith("ff.w2"):
                        self.assertTrue(all(stride[-1] == 2 for _, stride in calls))
                self.assertTrue(all(module.forward is saved[name] for name, module in self.layers.items()))
        self.assertEqual(pointers, [(id(p), p.data_ptr(), p.dtype) for p in self.owner.parameters()])
        self.assertNotIn("forward", self.owner.decoder.__dict__)

    def test_exception_and_dynamic_fallback_restore(self):
        request = self.request()
        original = self.owner.decoder.forward
        with torch.inference_mode():
            request.install()
            try:
                # A novel linear layout is retried using the native batch8 path.
                request.batch = 99
                with patch.object(request, "fn", side_effect=RuntimeError("decode failed")):
                    with self.assertRaisesRegex(RuntimeError, "decode failed"):
                        request.decode(self.z)
                self.assertFalse(request.active)
                self.assertEqual(request.depth, 0)
            finally:
                request.restore()
        self.assertEqual(self.owner.decoder.forward, original)
        self.assertTrue(all("forward" not in module.__dict__ for module in self.layers.values()))
        with torch.inference_mode():
            expected = torch.cat([self.owner._decode_tile(part) for part in self.z.split(8)])
            # Only the large outer call sees an unverified 255-token layout.
            # The retry must bypass splitting and use the native eight-tile path.
            def novel_layout(x):
                if x.shape[0] > 8:
                    tokens = x.flatten(2).transpose(1, 2)[:, :255]
                    return self.owner.decoder.x_embedder(tokens)
                return original(x)
            self.owner.decoder.forward = novel_layout
            request = self.request()
            request.install()
            try:
                self.owner.seen.clear()
                actual = request.decode(self.z)
                self.assertTrue(request.fallback)
                self.assertEqual(self.owner.seen, [32, 8, 8, 8, 8])
                self.assertEqual(sum(request.calls.values()), 0)
                self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)))
                self.assertFalse(request.active)
                self.assertEqual(request.depth, 0)
            finally:
                request.restore()
            self.assertIs(self.owner.decoder.forward, novel_layout)
            del self.owner.decoder.forward
        self.assertEqual(self.owner.decoder.forward, original)
        self.assertTrue(all("forward" not in module.__dict__ for module in self.layers.values()))

    def test_thread_and_nested_isolation(self):
        request = self.request()
        request.install()
        failures = []
        def other_thread():
            try:
                with torch.inference_mode():
                    self.owner._decode_tile(self.z)
            except Exception as exc:
                failures.append(exc)
        try:
            worker = threading.Thread(target=other_thread)
            worker.start()
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            self.assertFalse(failures)
            self.assertEqual(sum(request.calls.values()), 0)
            native = self.owner.decoder.transformer_blocks[0].attn.to_qkv.forward
            nested = [False]
            def trigger(x):
                if not nested[0]:
                    nested[0] = True
                    self.owner._decode_tile(self.z)
                return native(x)
            self.owner.decoder.transformer_blocks[0].attn.to_qkv.forward = trigger
            with torch.inference_mode():
                request.decode(self.z)
            self.assertEqual(set(request.calls.values()), {1})
            self.assertEqual(request.depth, 0)
        finally:
            request.restore()

    def test_switch_lock_and_full_tp2_transport(self):
        for rank in (0, 1):
            inputs = [torch.full((1, 24, 1, 16, 16), float(index)) for index in range(441)]
            waits, base = [], [0]
            def gather(out, send, **kwargs):
                self.assertTrue(kwargs["async_op"])
                count = send.shape[0]
                out[rank * count:(rank + 1) * count].copy_(send)
                remote = out[(1 - rank) * count:(2 - rank) * count]
                for index in range(count):
                    tile = base[0] + index * 2 + 1 - rank
                    remote[index].fill_(float(torch.tensor(tile).to(torch.bfloat16)) if tile < 441 else 0)
                base[0] += 64
                return SimpleNamespace(wait=lambda: waits.append(1))
            source = SimpleNamespace(_group_world=lambda group: (2, rank), _run_tiles=lambda *args: "native",
                                     dist=SimpleNamespace(all_gather_into_tensor=gather))
            run = tp2_tiles(source, 32, 8)
            with patch.dict(os.environ, {"H3_VAE_SPLIT_LINEAR": "0"}), torch.inference_mode():
                expected = run(inputs, self.owner._decode_tile, None)
            base[0] = 0
            self.owner.seen.clear()
            stream = io.StringIO()
            with patch.dict(os.environ, {"H3_VAE_SPLIT_LINEAR": "1"}), \
                    patch.object(vae_split, "_eligible", return_value=(self.owner, self.layers)), \
                    torch.inference_mode(), redirect_stdout(stream):
                actual = run(inputs, self.owner._decode_tile, None)
            self.assertTrue(torch.equal(torch.stack(expected).view(torch.int32), torch.stack(actual).view(torch.int32)))
            self.assertEqual(self.owner.seen, [32] * 6 + [8, 8, 8, 5 if rank == 0 else 4])
            self.assertIn("linears=98 calls=588 chunks=2352 hit=1 fallback=0", stream.getvalue())
            self.assertEqual(len(waits), 14)
            self.assertTrue(all("forward" not in module.__dict__ for module in self.layers.values()))
        with patch.dict(os.environ, {"H3_VAE_SPLIT_LINEAR": "0"}), patch.object(vae_split, "_eligible") as eligible:
            with vae_split.split_linear_decode(None, [], self.owner._decode_tile, 32, 8) as pair:
                self.assertEqual(pair, (self.owner._decode_tile, 8))
            eligible.assert_not_called()
        with patch.dict(os.environ, {"H3_VAE_SPLIT_LINEAR": "1"}), \
                patch.object(vae_split, "_eligible", return_value=(self.owner, self.layers)), redirect_stdout(io.StringIO()):
            with vae_split.split_linear_decode(None, [], self.owner._decode_tile, 32, 8):
                with vae_split.split_linear_decode(None, [], self.owner._decode_tile, 32, 8) as (_, batch):
                    self.assertEqual(batch, 8)

    def test_full_batch_keeps_decode_unwrapped(self):
        self.owner.decoder._h3_vae_fusion = True
        fn = self.owner._decode_tile
        with patch.dict(os.environ, H3_VAE_FUSION="1", H3_VAE_FULL_BATCH="1", H3_VAE_SPLIT_LINEAR="1"), (
                patch.object(vae_split, "_eligible", return_value=(self.owner, self.layers))
        ), patch.object(vae_split, "_Request", side_effect=AssertionError("unexpected wrapper")), torch.inference_mode():
            with vae_split.split_linear_decode(None, [], fn, 32, 8) as (decode, batch):
                self.assertIs(decode, fn)
                self.assertEqual(batch, 32)
                for size in (32, 29, 28):
                    decode(self.z[:size])
                self.assertTrue(all("forward" not in layer.__dict__ for layer in self.layers.values()))
        self.assertEqual(self.owner.seen, [32, 29, 28])

    @patch.dict(os.environ, H3_VAE_FULL_BATCH="0")
    def test_fusion_owns_projection_splits(self):
        decoder = self.owner.decoder
        decoder._h3_vae_fusion = decoder._h3_fusion_ready = True
        observed = {layer: [] for name, layer in self.layers.items()
                    if name.endswith(("x_embedder", "ff.w1", "proj_out"))}
        native = nn.Linear.forward

        def observe(layer, x):
            if layer in observed:
                observed[layer].append(x.size(0))
            return native(layer, x)

        stream = io.StringIO()
        with patch.dict(os.environ, H3_VAE_SPLIT_LINEAR="1", H3_VAE_FUSION="1"), (
                patch.object(vae_split, "_eligible", return_value=(self.owner, self.layers))
        ), patch.object(nn.Linear, "forward", observe), torch.inference_mode(), redirect_stdout(stream):
            with vae_split.split_linear_decode(None, [], self.owner._decode_tile, 32, 8) as (decode, batch):
                self.assertEqual(batch, 32)
                self.assertNotIn("forward", decoder.__dict__)
                for size in (32, 29, 28):
                    decode(self.z[:size])
        self.assertEqual(len(observed), 26)
        for sizes in observed.values():
            self.assertEqual(sizes, [32, 8, 8, 8, 5, 8, 8, 8, 4])
        self.assertTrue(all("forward" not in layer.__dict__ for layer in self.layers.values()))
        self.assertEqual(self.owner.seen, [32, 8, 8, 8, 5, 8, 8, 8, 4])
        self.assertIn("fusion=1 hit=1 fallback=0", stream.getvalue())

    def test_grid_metadata_and_basic_fallbacks(self):
        class NPUView(torch.Tensor):
            @property
            def device(self):
                return SimpleNamespace(type="npu")
        raw = torch.zeros(1, 24, 1, 256, 256).as_subclass(NPUView)
        tiles = [raw[..., y:y + 16, x:x + 16] for y in range(0, 241, 12) for x in range(0, 241, 12)]
        self.assertTrue(vae_split._tile_grid(tiles))
        self.assertFalse(vae_split._tile_grid(tiles[:-1]))
        swapped = tiles.copy()
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertFalse(vae_split._tile_grid(swapped))
        self.assertFalse(vae_split._tile_grid([tile.as_subclass(torch.Tensor) for tile in tiles]))
        for chunk, batch in ((16, 8), (32, 16), (32, 1)):
            with torch.inference_mode():
                self.assertIsNone(vae_split._eligible(None, tiles, self.owner._decode_tile, chunk, batch))
        self.assertIsNone(vae_split._eligible(None, tiles, self.owner._decode_tile, 32, 8))

    def test_native_contract_and_eligibility(self):
        path = Path(os.getenv("OMNI_SOURCE", ROOT.parent / "vllm-omni")) / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"
        if not path.exists():
            self.skipTest("requires pinned Omni source")
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign))
                     or isinstance(node, ast.ImportFrom) and node.module == "__future__"]
        scope = dict(torch=torch, nn=nn, F=F, math=math, __name__="h3_split_test_native")
        exec(compile(tree, str(path), "exec"), scope)
        source = SimpleNamespace(**scope)
        config = {"_class_name": "MiniMaxH3ImageVAE", "vit_decoder_2d": True,
                  "latent_channels": 24, "latents_mean": [0] * 24, "latents_std": [1] * 24,
                  "vit_decoder_kwargs": {"heads": 8, "dim_head": 128, "num_layers": 24,
                                         "rope_dim_ratio": 1, "rope_theta": 10000}}
        with torch.device("meta"):
            owner = source.MiniMaxH3ImageVAE(config).eval()
            owner.prepare_decoder_weights(torch.bfloat16)
            tiles = [torch.empty(1, 24, 1, 16, 16)] * 441
        selected = vae_split._native_linears(source, owner, torch.device("meta"))
        self.assertEqual(len(selected), 98)
        owner.train()
        self.assertIsNone(vae_split._native_linears(source, owner, torch.device("meta")))
        owner.eval()
        owner.tile_size = 512
        self.assertIsNone(vae_split._native_linears(source, owner, torch.device("meta")))
        owner.tile_size = 256
        with torch.inference_mode(), patch.object(vae_split, "_tile_grid", return_value=True), \
                patch.object(torch, "is_autocast_enabled", return_value=True), \
                patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16):
            self.assertIsNotNone(vae_split._eligible(source, tiles, owner._decode_tile, 32, 8))
            def _decode_tile(z):
                return owner._decode_tile(z)
            self.assertIsNone(vae_split._eligible(source, tiles, _decode_tile, 32, 8))
            with patch.object(torch, "get_autocast_dtype", return_value=torch.float16):
                self.assertIsNone(vae_split._eligible(source, tiles, owner._decode_tile, 32, 8))
        with patch.dict(os.environ, H3_VAE_FUSION="1"):
            decoder = owner.decoder
            decoder._h3_vae_fusion = True
            decoder._h3_fusion_prepare = lambda *_: None
            hook = decoder.register_forward_pre_hook(decoder._h3_fusion_prepare)
            self.assertEqual(len(vae_split._native_linears(source, owner, torch.device("meta"))), 98)
            hook.remove()
            block = decoder.transformer_blocks[0]
            block._h3_fused_forward = block.forward = lambda x, rope: x
            self.assertEqual(len(vae_split._native_linears(source, owner, torch.device("meta"))), 98)
            block.forward = lambda x, rope: x
            self.assertIsNone(vae_split._native_linears(source, owner, torch.device("meta")))
            del block.forward
        handle = owner.decoder.x_embedder.register_forward_pre_hook(lambda *_: None)
        self.assertIsNone(vae_split._native_linears(source, owner, torch.device("meta")))
        handle.remove()
        self.assertEqual(len(vae_split._native_linears(source, owner, torch.device("meta"))), 98)


if __name__ == "__main__":
    unittest.main(verbosity=2)
