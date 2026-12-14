"""CPU checks for the optional H3 uncompressed RGB response path."""
import base64
import io
import os
from pathlib import Path
import runpy
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "plugin")]
import direct_png
import launch


class DirectPNG(unittest.TestCase):
    @patch.dict(os.environ, H3_DIRECT_PNG="1")
    def test_stdlib_base64_fallback(self):
        with patch.dict(sys.modules, pybase64=None):
            module = runpy.run_path(str(ROOT / "plugin/direct_png.py"))
        self.assertIs(module["pybase64"], base64)
        pipeline, server = self.endpoints()
        module["install"](pipeline, server)
        frame = torch.arange(18, dtype=torch.uint8).reshape(1, 2, 3, 3)
        image = pipeline.get_minimax_h3_image_post_process_func(None)(frame)[0]
        encoded = server._build_image_generation_response(image, format="png", output_compression=100)
        self.assertEqual(encoded, base64.b64encode(direct_png.direct_png(frame[0].numpy())).decode("ascii"))

    def test_round_trip(self):
        rng = np.random.default_rng(42)
        for h, w in ((1, 1), (3, 17), (255, 85), (4096, 4096)):
            with self.subTest(size=(w, h)):
                rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                png = direct_png.direct_png(rgb)
                self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
                offset = 8
                for tag in (b"IHDR", b"IDAT", b"IEND"):
                    length, name = struct.unpack_from(">I4s", png, offset)
                    self.assertEqual(name, tag)
                    data = png[offset + 8:offset + 8 + length]
                    crc, = struct.unpack_from(">I", png, offset + 8 + length)
                    self.assertEqual(zlib.crc32(data, zlib.crc32(tag)), crc)
                    if tag == b"IHDR":
                        self.assertEqual(struct.unpack(">IIBBBBB", data), (w, h, 8, 2, 0, 0, 0))
                    elif tag == b"IDAT":
                        self.assertEqual(data[:2], b"\x78\x01")
                        raw = np.frombuffer(zlib.decompress(data), dtype=np.uint8).reshape(h, -1)
                        self.assertFalse(raw[:, 0].any())
                        self.assertTrue(np.array_equal(raw[:, 1:], rgb.reshape(h, -1)))
                    else:
                        self.assertEqual(length, 0)
                    offset += length + 12
                self.assertEqual(offset, len(png))
                with Image.open(io.BytesIO(png)) as image:
                    self.assertEqual((image.mode, image.size), ("RGB", (w, h)))
                    self.assertTrue(np.array_equal(np.asarray(image), np.asarray(Image.fromarray(rgb))))

    def test_fused_slot_bit_exact(self):
        fn = direct_png._library()
        self.assertIsNotNone(fn)
        rng = np.random.default_rng(39)
        for h, w in ((1, 1), (2, 7), (3, 17), (1, 21845), (255, 85), (4096, 4096)):
            with self.subTest(shape=(h, w)):
                rgb = rng.integers(256, size=(h, w, 3), dtype=np.uint8)
                png = direct_png.direct_png(rgb)
                if h == 4096:
                    self.assertEqual(len(png), 50339652)
                stash = {}
                key = direct_png._encode_into_slot(fn, None, stash, rgb=rgb)
                view, release = stash.pop(key)
                try:
                    self.assertTrue(view.readonly)
                    self.assertEqual(view, base64.b64encode(png))
                finally:
                    release()

    def test_non_rgb_guard(self):
        for array in (np.zeros((2, 3, 4), np.uint8), np.zeros((2, 3), np.uint8),
                      np.zeros((2, 3, 3), np.uint16), np.empty((0, 2, 3), np.uint8)):
            with self.assertRaises(ValueError):
                direct_png.direct_png(array)

    @staticmethod
    def endpoints():
        def native(images, output_type="pil"):
            if output_type == "latent":
                return images
            if output_type == "np":
                return images.numpy()
            return [Image.fromarray(rgb.numpy()) for rgb in images]

        server = SimpleNamespace(encode_image_base64_with_compression=Mock(return_value="native"))
        def build(*args, **kwargs):
            return server.encode_image_base64_with_compression(*args, **kwargs)
        server._build_image_generation_response = build
        return SimpleNamespace(get_minimax_h3_image_post_process_func=lambda cfg: native), server

    @patch.dict(os.environ, H3_DIRECT_PNG="1")
    def test_rgb_hook_no_pil_conversion(self):
        pipeline, server = self.endpoints()
        original = server.encode_image_base64_with_compression
        direct_png.install(pipeline, server)
        encode = server.encode_image_base64_with_compression
        direct_png.install(pipeline, server)
        self.assertIs(encode, server.encode_image_base64_with_compression)
        post = pipeline.get_minimax_h3_image_post_process_func(None)
        frames = torch.arange(90, dtype=torch.uint8).reshape(2, 3, 5, 3)
        with patch.object(Image, "fromarray", side_effect=AssertionError("unexpected PIL copy")):
            for image, frame, level in zip(post(frames), frames, (99, 100)):
                self.assertIsInstance(image, Image.Image)
                self.assertEqual(image.size, (5, 3))
                raw = base64.b64decode(server._build_image_generation_response(image, format="png", output_compression=level))
                with Image.open(io.BytesIO(raw)) as check:
                    self.assertTrue(np.array_equal(np.asarray(check), frame.numpy()))
        original.assert_not_called()
        self.assertIs(post(frames, "latent"), frames)
        self.assertTrue(np.array_equal(post(frames, "np"), frames.numpy()))

    @patch.dict(os.environ, H3_DIRECT_PNG="1")
    def test_fallback(self):
        pipeline, server = self.endpoints()
        original = server.encode_image_base64_with_compression
        direct_png.install(pipeline, server)
        post = pipeline.get_minimax_h3_image_post_process_func(None)
        encode = server._build_image_generation_response
        edit_image = post(torch.ones((1, 3, 4, 3), dtype=torch.uint8))[0]
        self.assertEqual(server.encode_image_base64_with_compression(edit_image), "native")
        original.reset_mock()
        for channels, fmt, level in ((4, "png", 100), (3, "jpeg", 100), (3, "webp", 90), (3, "png", 98)):
            pixels = torch.arange(6 * channels, dtype=torch.uint8).reshape(1, 2, 3, channels)
            image = post(pixels)[0]
            self.assertEqual(encode(image, fmt, level), "native")
            forwarded = original.call_args.args[0]
            self.assertIs(type(forwarded), Image.Image)
            self.assertTrue(np.array_equal(np.asarray(forwarded), pixels[0].numpy()))
            original.assert_called_once_with(forwarded, format=fmt, output_compression=level)
            original.reset_mock()
        gray = Image.new("L", (2, 3))
        self.assertEqual(encode(gray), "native")
        original.assert_called_once_with(gray, format="png", output_compression=100)

    def test_launch_flag(self):
        for env, value, path in (({}, "1", "plugin/direct_png.py"), ({"H3_DIRECT_PNG": "0"}, "0", "serve.py")):
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["launch.py", "--dry-run"]), \
                    patch("builtins.print") as log:
                launch.main()
                self.assertEqual(os.environ["H3_DIRECT_PNG"], value)
                self.assertIn(str(ROOT / path), log.call_args.args[0])
                if value == "0":
                    pipeline, server = self.endpoints()
                    original = server.encode_image_base64_with_compression
                    direct_png.install(pipeline, server)
                    self.assertIs(original, server.encode_image_base64_with_compression)
        with patch.dict(os.environ, H3_DIRECT_PNG="true"), patch.object(sys, "argv", ["launch.py", "--dry-run"]), \
                patch.object(sys, "stderr"), self.assertRaises(SystemExit):
            launch.main()
