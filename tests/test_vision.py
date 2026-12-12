"""Vision-only host storage must preserve normal text and vision behavior."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from h3_a3 import VisionOnDemand, split_encoder


class VisionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_vision_only(self):
        class Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = nn.Linear(4, 4)
                self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
                self.merger = nn.Linear(4, 4)
                self.deepstack_merger_list = nn.ModuleList([nn.Linear(4, 4)])

            def forward(self, x):
                h = self.patch_embed(x)
                for layer in self.blocks:
                    h = layer(h)
                return self.merger(h), self.deepstack_merger_list[0](h)

        class Decoder(nn.Linear):
            def __init__(self, prefix):
                super().__init__(4, 4)

        class Encoder(nn.Module):
            tp_size = 2
            is_loaded = True
            device_target = torch.device("cpu")

            def load_to_device(self):
                raise AssertionError("unexpected transfer")

        mod = NS(MiniMaxH3Qwen3VLTextDecoderLayer=Decoder, MiniMaxH3Qwen3VLEncoder=Encoder,
                 MiniMaxH3Qwen3VLVisionModel=Vision)
        split_encoder(mod, 0, True)
        encoder = Encoder()
        with torch.device("meta"):
            encoder.vision = Vision()
            self.assertEqual(encoder.vision.merger.weight.device.type, "cpu")
            self.assertEqual(Decoder(prefix="text_encoder.text_model.layers.0").weight.device.type, "meta")
        encoder.text_model = nn.Module()
        layer = Decoder(prefix="text_encoder.text_model.layers.0")
        encoder.text_model.layers = nn.ModuleList([layer])
        x = torch.randn(3, 4)
        expected = encoder.vision(x)
        original = layer(x)
        encoder.load_to_device()
        encoder.load_to_device()
        self.assertIs(encoder.text_model.layers[0], layer)
        self.assertTrue(torch.equal(layer(x), original))
        self.assertIsInstance(encoder.vision.blocks[1], VisionOnDemand)
        self.assertIsInstance(encoder.vision.patch_embed, nn.Linear)
        self.assertIsInstance(encoder.vision.merger, VisionOnDemand)
        for a, b in zip(expected, encoder.vision(x)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(encoder.vision.merger(x.to("meta")).device.type, "meta")
        self.assertEqual(encoder.vision.merger.block.weight.device.type, "cpu")
