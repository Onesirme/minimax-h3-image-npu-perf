"""CPU checks. Set OMNI_SOURCE to the checkout used by the evaluator image."""
import ast
import importlib.metadata
import math
import os
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "plugin")]
import h3_a3
import launch

SRC = Path(os.getenv("OMNI_SOURCE", ROOT.parent / "vllm-omni")) / "vllm_omni"
DIR = SRC / "diffusion/models/minimax_h3"


def upstream():
    # Run the three unmodified, pure PyTorch functions without importing NPU dependencies.
    source = (DIR / "image_vae.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("_split_tiles", "_blend", "_assemble_tiles")]
    scope = dict(torch=torch, Sequence=Sequence, math=math, MINIMAX_H3_IMAGE_VAE_RATIO=16)
    exec(compile(tree, "image_vae.py", "exec"), scope)
    return SimpleNamespace(**scope)


class Local(unittest.TestCase):
    def test_profiles(self):
        for n in (1, 2, 4, 8):
            flags = launch.profile(n, 20 if n == 2 else 0)
            for option in ("--num-gpus", "--tensor-parallel-size", "--text-encoder-tp-size"):
                self.assertEqual(flags[flags.index(option)+1], str(n))
            self.assertEqual("--diffusion-offload-config" in flags, n == 1)
        for n, layers in ((2, 51), (2, -1), (4, 1), (3, 0)):
            with self.assertRaises(ValueError):
                launch.profile(n, layers)

    def test_plugin(self):
        entries = importlib.metadata.entry_points(group="vllm_omni.general_plugins", name="h3_a3")
        self.assertIs(next(iter(entries)).load(), h3_a3.register)

    @unittest.skipUnless(DIR.exists(), "requires the vLLM-Omni checkout")
    def test_contract(self):
        serve = (SRC / "entrypoints/cli/serve.py").read_text(encoding="utf8")
        for opt in ("--num-gpus", "--usp", "--text-encoder-tp-size", "--diffusion-offload-config",
                    "--disable-multithread-weight-load", "--stage-init-timeout", "--init-timeout"):
            self.assertIn('"' + opt + '"', serve)
        enc = (DIR / "encoder.py").read_text(encoding="utf8")
        for marker in ('prefix: str = "text_encoder.text_model"', 'prefix=f"{prefix}.layers.{layer_idx}"',
                       'class MiniMaxH3Qwen3VLTextDecoderLayer(', 'def load_to_device(self)'):
            self.assertIn(marker, enc)
        pipeline = (DIR / "pipeline_minimax_h3_image.py").read_text(encoding="utf8")
        self.assertIn("self.text_encoder.load_to_device()", pipeline)

    @unittest.skipUnless(DIR.exists(), "requires the vLLM-Omni checkout")
    def test_tile_parity(self):
        ref = upstream()
        calls = []
        def counted(*args, **kwargs):
            calls.append(kwargs["dim"])
            return ref._blend(*args, **kwargs)
        ref._assemble_tiles.__globals__["_blend"] = counted
        fast = h3_a3.row_assembler(ref._assemble_tiles, counted)
        torch.set_num_threads(2)
        torch.manual_seed(36)
        for size, dtype in [((256, 256), torch.float32), ((512, 288), torch.float32),
                            ((864, 992), torch.float32), ((1024, 1024), torch.bfloat16),
                            ((4096, 4096), torch.bfloat16), ((4096, 4096), torch.float32)]:
            h, w = size
            _, heights, y = ref._split_tiles(h, 256, 64)
            _, widths, x = ref._split_tiles(w, 256, 64)
            rows = [[torch.randn(1, 3, 1, a, b, dtype=dtype) for b in widths] for a in heights]
            calls.clear()
            expected = ref._assemble_tiles(rows, y, x)
            before = len(calls)
            calls.clear()
            actual = fast(rows, y, x)
            self.assertEqual(actual.shape[-2:], (h, w))
            self.assertTrue(torch.equal(expected, actual), (size, dtype))
            if size == (4096, 4096):
                self.assertEqual((before, len(calls)), (840, 41))
            print(size, dtype, "exact match", actual.numel(), "values, blend calls", before, "->", len(calls))
            del expected, actual, rows

    def test_staged_encoder(self):
        class Block(nn.Module):
            def __init__(self, prefix):
                super().__init__()
                self.fc = nn.Linear(8, 8, dtype=torch.bfloat16)
                self.register_buffer("s", torch.ones(8, dtype=torch.bfloat16))

            def forward(self, x, *, position_embeddings):
                return self.fc(x) * self.s + position_embeddings

        class Owner(nn.Module):
            tp_size = 2
            is_loaded = True
            device_target = torch.device("cpu")

            def load_to_device(self):
                raise AssertionError("unexpected full transfer")

        module = SimpleNamespace(MiniMaxH3Qwen3VLTextDecoderLayer=Block, MiniMaxH3Qwen3VLEncoder=Owner)
        h3_a3.split_encoder(module, 2)
        # Check placement before loading without requiring a second physical device.
        with torch.device("meta"):
            self.assertEqual(Block(prefix="text_encoder.text_model.layers.1").fc.weight.device.type, "cpu")
            self.assertEqual(Block(prefix="text_encoder.text_model.layers.2").fc.weight.device.type, "meta")
        obj = Owner()
        obj.vision, obj.text_model = nn.Identity(), nn.Module()
        obj.text_model.layers = nn.ModuleList(Block(prefix=f"text_encoder.text_model.layers.{i}") for i in range(4))
        x = torch.randn(4, 8, dtype=torch.bfloat16)
        def run(x):
            for b in obj.text_model.layers:
                x = b(x, position_embeddings=x)
            return x
        with torch.inference_mode():
            reference = run(x)
            obj.load_to_device()
            obj.load_to_device()
            self.assertTrue(torch.equal(run(x), reference))
            self.assertIsInstance(obj.text_model.layers[1], h3_a3.HostBlock)
            self.assertIsInstance(obj.text_model.layers[2], Block)
            self.assertEqual(obj.text_model.layers[0](x.to("meta"), position_embeddings=x.to("meta")).device.type, "meta")
            self.assertTrue(torch.equal(run(x), reference))


if __name__ == "__main__":
    unittest.main(verbosity=2)
