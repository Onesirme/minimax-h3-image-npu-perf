import asyncio
import base64
import ctypes
import gc
import hashlib
import os
import random
import unittest
from unittest.mock import patch

import torch

import direct_png
import fast_json
import step_fast


def _reference_spans(pos):
    values = pos.reshape(-1).tolist()
    spans = []
    start = 0
    for end in range(1, len(values) + 1):
        if end == len(values) or values[end] != values[end - 1] + 1:
            spans.append((values[start], values[end - 1] + 1, start, end))
            start = end
    return spans


class SpanTests(unittest.TestCase):
    def test_position_dtypes(self):
        for dtype in (torch.int8, torch.uint8, torch.int32, torch.int64, torch.bfloat16, torch.float32):
            pos = torch.tensor([0, 1, 2, 8, 7, 8], dtype=dtype)
            self.assertEqual(step_fast._contiguous_spans(pos), _reference_spans(pos))
        for dtype in (torch.int8, torch.uint8, torch.int64):
            bounds = torch.iinfo(dtype)
            pos = torch.tensor([bounds.max, bounds.min], dtype=dtype)
            self.assertEqual(step_fast._contiguous_spans(pos), _reference_spans(pos))

    def check_partition(self, text, image, length):
        for pos in (text, image):
            self.assertEqual(step_fast._contiguous_spans(pos), _reference_spans(pos))
        for padding in (False, True):
            with patch.object(step_fast, "_contiguous_spans", _reference_spans):
                expected = step_fast._verify_partition(text, image, length, allow_padding=padding)
            actual = step_fast._verify_partition(text, image, length, allow_padding=padding)
            self.assertEqual(actual, expected)

    def test_edge_cases(self):
        for a, b, n in [
            ([], [], 0), ([], [0], 1), ([0, 1], [2, 3], 4),
            ([0, 1, 6], [2, 3], 8), ([0, 1, 1], [2], 4),
            ([0, 1], [1, 2], 4), ([0, 5], [2, 3], 4),
            ([-1], [1], 2), ([3, 0], [1, 2], 4),
            ([2**63 - 1, -(2**63)], [], 2),
        ]:
            self.check_partition(torch.tensor(a, dtype=torch.long), torch.tensor(b, dtype=torch.long), n)

    def test_random_strided_and_disjoint(self):
        rng = random.Random(5701)
        for n in (2, 8, 257, 4097):
            for _ in range(10):
                pos = torch.tensor([rng.randrange(-1, n + 1) for _ in range(n * 2)], dtype=torch.int32)
                self.check_partition(pos[::2], pos[1::2], n)
                order = list(range(n))
                rng.shuffle(order)
                ids = torch.tensor(order)
                self.check_partition(ids[::2], ids[1::2], n)
        positions = torch.arange(49584).reshape(3, 16528)
        self.check_partition(positions[:, :120], positions[:, 120:16504], positions.numel())


class Encoder:
    @staticmethod
    def b64(src, length, dst):
        data = base64.b64encode(ctypes.string_at(src, length))
        ctypes.memmove(dst, data, len(data))


class FramedTests(unittest.IsolatedAsyncioTestCase):
    def response(self):
        raw = bytearray(range(128))
        stash = {}
        key = direct_png._encode_into_slot(Encoder, raw, stash)
        encoded = base64.b64encode(raw)
        pool = direct_png._b64_pool(len(encoded))
        self.assertEqual(pool.qsize(), 2)
        prefix, suffix = b'{"data":[{"b64_json":"', b'"}]}'
        framed = fast_json._Framed([prefix, stash[key][0], suffix], stash)
        return framed, pool, prefix + encoded + suffix

    async def test_body_order_length_and_hash(self):
        for size in (0, 1, 4, 7, 172, 512):
            response, pool, expected = self.response()
            parts, flags, sizes = [], [], []

            async def send(msg):
                self.assertEqual(pool.qsize(), 2)
                if msg["type"] == "http.response.start":
                    self.assertEqual(int(dict(msg["headers"])[b"content-length"]), len(expected))
                    return
                if isinstance(msg["body"], memoryview):
                    sizes.append(len(msg["body"]))
                flags.append(msg["more_body"])
                parts.append(bytes(msg["body"]))

            with patch.dict(os.environ, H3_FAST_JSON_CHUNK_BYTES=str(size)):
                await response({}, None, send)
            self.assertEqual(flags, [True] * (len(parts) - 1) + [False])
            self.assertEqual(sizes, [min(size, 172 - i) for i in range(0, 172, size)] if size else [172])
            self.assertEqual(hashlib.sha256(b"".join(parts)).digest(), hashlib.sha256(expected).digest())
            self.assertFalse(response.stash)
            self.assertEqual(pool.qsize(), 3)

    async def test_final_slice_without_suffix(self):
        response = fast_json._Framed([memoryview(b"abcdefgh")], {})
        messages = []

        async def send(msg):
            if msg["type"] == "http.response.body":
                messages.append((bytes(msg["body"]), msg["more_body"]))

        with patch.dict(os.environ, H3_FAST_JSON_CHUNK_BYTES="4"):
            await response({}, None, send)
        self.assertEqual(messages, [(b"abcd", True), (b"efgh", False)])

    async def test_disconnect_and_cancel_preserve_transport_lease(self):
        for error in (BrokenPipeError, asyncio.CancelledError):
            response, pool, _ = self.response()
            retained = []

            async def send(msg):
                if isinstance(msg.get("body"), memoryview):
                    retained.append(msg["body"])
                    if len(retained) == 2:
                        raise error()

            with patch.dict(os.environ, H3_FAST_JSON_CHUNK_BYTES="4"), self.assertRaises(error):
                await response({}, None, send)
            response.close()
            self.assertFalse(response.stash)
            self.assertEqual(pool.qsize(), 2)
            self.assertEqual(b"".join(retained), base64.b64encode(bytes(range(128)))[:8])
            retained.clear()
            gc.collect()
            self.assertEqual(pool.qsize(), 3)

    async def test_default_chunk_size(self):
        size = 4 * 1024 * 1024
        response = fast_json._Framed([memoryview(bytes(size + 1))], {})
        lengths = []

        async def send(msg):
            if msg["type"] == "http.response.body":
                lengths.append((len(msg["body"]), msg["more_body"]))

        with patch.dict(os.environ):
            os.environ.pop("H3_FAST_JSON_CHUNK_BYTES", None)
            await response({}, None, send)
        self.assertEqual(lengths, [(size, True), (1, False)])
