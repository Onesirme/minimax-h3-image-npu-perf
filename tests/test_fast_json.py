"""CPU tests for the generation-only serializer, using Omni's actual response models."""
import asyncio
import base64
import threading
import io
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from starlette.responses import Response

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugin"))
import fast_json
import launch
from h3_alias import ImageModelAlias


class FastJSON(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(os.getenv("OMNI_SOURCE", "/vllm-workspace/vllm-omni"))
        api = source / "vllm_omni/entrypoints/openai"
        if not (api / "protocol/images.py").exists():
            raise unittest.SkipTest("requires pinned Omni source")
        # Load the exact model definitions without importing the NPU server.
        utils = SimpleNamespace(**runpy.run_path(str(api / "image_api_utils.py")))
        with patch.dict(sys.modules, {"vllm_omni.entrypoints.openai.image_api_utils": utils}):
            models = runpy.run_path(str(api / "protocol/images.py"))
        cls.model = models["ImageGenerationResponse"]
        cls.item = models["ImageData"]
        cls.encode = staticmethod(utils.encode_png_uncompressed)

    def setUp(self):
        self.image = Image.new("RGB", (19, 13), (11, 22, 33))
        self.png = bytes(self.encode(self.image))
        value = base64.b64encode(self.png).decode()
        self.result = self.model(created=123, data=[self.item(b64_json=value)],
                                 size="19x13", output_format="png",
                                 metrics={"stage_durations": {"0": 0.125}, "peak_memory_mb": None})

    def invoke(self, flag="1"):
        server = SimpleNamespace(ImageGenerationResponse=self.model, ImageData=self.item,
                                 _build_image_generation_response=lambda: self.result)
        with patch.dict(os.environ, H3_FAST_JSON=flag), patch.dict(
                sys.modules, {"vllm_omni.entrypoints.openai.api_server": server}):
            ImageModelAlias(None)
            return server._build_image_generation_response()

    def test_equivalent_png_and_metadata(self):
        self.result.data.append(self.item(b64_json=self.result.data[0].b64_json,
                                          revised_prompt='line\n"雨"\\\t\u0000'))
        self.result.metrics["data"] = [{"b64_json": '"}]}'}]
        response = self.invoke()
        self.assertIsInstance(response, Response)
        self.assertEqual(response.media_type, "application/json")
        self.assertEqual(int(response.headers["content-length"]), len(response.body))
        actual = json.loads(response.body)
        self.assertEqual(actual, json.loads(self.result.model_dump_json()))
        for item in actual["data"]:
            payload = base64.b64decode(item["b64_json"], validate=True)
            self.assertEqual(payload, self.png)
            with Image.open(io.BytesIO(payload)) as decoded:
                self.assertEqual(decoded.convert("RGB").tobytes(), self.image.tobytes())

        for value in ('a"bc', "ab\\c", "ab\nc", "ab c", "a=bc", "ab!c", "QQ="):
            with self.subTest(b64_json=value):
                self.result.data[0].b64_json = value
                expected = self.result.model_dump(mode="json")
                resp = self.invoke()
                self.assertIsInstance(resp, Response)
                self.assertEqual(json.loads(resp.body), expected)

    def test_fallback(self):
        self.assertIs(self.invoke("0"), self.result)
        for model in (self.result, self.result.data[0]):
            with patch.dict(model.__dict__, unexpected=True):
                self.assertIs(self.invoke(), self.result)
        item = self.result.data[0]
        item.url = "https://example.invalid/"
        self.assertIs(self.invoke(), self.result)
        item.url = None
        for bad in (None, "", "非abc"):
            with self.subTest(b64_json=bad):
                item.b64_json = bad
                self.assertIs(self.invoke(), self.result)
        self.result.data = []
        self.assertIs(self.invoke(), self.result)
        self.result = Response(b"file")
        self.assertIs(self.invoke(), self.result)

    def test_launch(self):
        for count, flag, expected in [(2, None, "1"), (2, "0", "0"), (1, None, "0"), (4, "1", "0")]:
            env = {} if flag is None else {"H3_FAST_JSON": flag}
            with patch.dict(os.environ, env, clear=True), patch("builtins.print"), \
                    patch.object(sys, "argv", ["launch.py", "--dry-run", "--devices", str(count)]):
                launch.main()
                self.assertEqual(os.environ["H3_FAST_JSON"], expected)
        with patch.dict(os.environ, {"H3_FAST_JSON": "bad"}, clear=True), \
                patch.object(sys, "argv", ["launch.py", "--dry-run"]), \
                patch.object(sys, "stderr"), self.assertRaises(SystemExit):
            launch.main()

    def test_worker_bound(self):
        for count, expected in ((1, 1), (2, 1), (3, 2), (32, 2)):
            with patch.object(os, "sched_getaffinity", return_value=set(range(count))), (
                    patch.object(Path, "read_text", side_effect=OSError)):
                self.assertEqual(fast_json._workers(), expected)
        with patch.object(os, "sched_getaffinity", return_value=set(range(8))), (
                patch.object(Path, "exists", return_value=True)), (
                patch.object(Path, "read_text", return_value="200000 100000")):
            self.assertEqual(fast_json._workers(), 1)

    @patch.dict(os.environ, H3_ASYNC_POSTPROC="1", H3_FAST_JSON="1", H3_DIRECT_PNG="1")
    def test_async_generation(self):
        import direct_png
        import torch

        threads = set()
        loop_thread = threading.get_ident()
        server = SimpleNamespace(ImageGenerationResponse=self.model, ImageData=self.item,
                                 _image_json_response=lambda r: r,
                                 encode_image_base64_with_compression=lambda image: "native")
        def build(request, images):
            threads.add(threading.get_ident())
            value = server.encode_image_base64_with_compression(images[0])
            return self.model(created=123, data=[self.item(b64_json=value)], size="19x13",
                              output_format="png", metrics=self.result.metrics)
        server._build_image_generation_response = build
        pipeline = SimpleNamespace(get_minimax_h3_image_post_process_func=lambda cfg:
                                   lambda images, output_type: images.numpy())
        direct_png.install(pipeline, server)
        post = pipeline.get_minimax_h3_image_post_process_func(None)
        frames = torch.tensor([11, 22, 33], dtype=torch.uint8).expand(1, 13, 19, 3).contiguous()
        with patch.object(os, "sched_getaffinity", return_value={0}):
            fast_json.install(server)
        request = SimpleNamespace(response_format="b64_json", output_format="png")
        responses = [server._build_image_generation_response(request=request, images=post(frames))
                     for _ in range(5)]
        self.assertFalse(threads)
        self.addCleanup(responses[0].pool.shutdown)

        async def check(response):
            messages = []
            async def send(event):
                messages.append(event)
            await response({"type": "http"}, None, send)
            body = messages[1]["body"]
            self.assertEqual(int(dict(messages[0]["headers"])[b"content-length"]), len(body))
            obj = json.loads(body)
            expected = self.result.model_dump(mode="json")
            raw = base64.b64decode(obj["data"][0]["b64_json"], validate=True)
            with Image.open(io.BytesIO(raw)) as decoded:
                self.assertEqual(decoded.tobytes(), self.image.tobytes())
            expected["data"][0]["b64_json"] = obj["data"][0]["b64_json"]
            self.assertEqual(obj, expected)

        async def run():
            await asyncio.gather(*(check(response) for response in responses))
        asyncio.run(run())
        self.assertNotIn(loop_thread, threads)
        self.assertEqual(len(threads), 1)

    def test_4k_serialization(self):
        if os.getenv("H3_TEST_4K") != "1":
            self.skipTest("set H3_TEST_4K=1 for 67 MB serialization")
        png = self.encode(Image.new("RGB", (4096, 4096), (3, 7, 19)))
        value = base64.b64encode(png).decode("ascii")
        self.result.data[0].b64_json = value
        self.result.size = "4096x4096"
        native = self.result.model_dump(mode="json")
        self.assertEqual(json.loads(self.invoke().body), native)

        def timing(fn):
            samples = []
            for _ in range(12):
                start = perf_counter_ns()
                result = fn()
                samples.append((perf_counter_ns() - start) / 1e6)
                del result
            return median(samples[2:])

        baseline = timing(lambda: json.dumps(native))
        fast = timing(lambda: fast_json.serialize(self.result, self.model, self.item))
        print(f"b64_bytes={len(value)} json.dumps_ms={baseline} fast_ms={fast} lt15={fast < 15}")


class PostprocessPacing(unittest.IsolatedAsyncioTestCase):
    async def test_admission_pacing(self):
        import direct_png

        class Scheduler:
            waiting = 0

            def num_waiting_requests(self):
                return self.waiting

            def should_end_admission_wait(self, decision, **kwargs):
                return True

        scheduler = Scheduler()
        decision = SimpleNamespace(deadline=0, max_batch=3)
        direct_png.patch_wait(Scheduler)
        now = 10.0
        sleeps = []

        def admit():
            scheduler.waiting = 3
            scheduler.should_end_admission_wait(decision, now=now, stable_since=now)
            scheduler.waiting = 0

        async def sleep(delay):
            nonlocal now
            sleeps.append(round(delay, 6))
            now += delay
            if scheduler.waiting:
                admit()

        with patch.object(fast_json, "_admission", None), patch.object(
                fast_json, "perf_counter", side_effect=lambda: now), patch.object(
                asyncio, "sleep", side_effect=sleep):
            await fast_json._pace(.4)
            admit()
            now += 13
            await fast_json._pace(.4)
            self.assertEqual(sleeps, [])
            scheduler.waiting = 2
            await fast_json._pace(.4)
            self.assertEqual(sleeps, [.02, .4])
            sleeps.clear()
            admit()
            now += .15
            await fast_json._pace(0)
            self.assertEqual(sleeps, [])
            await fast_json._pace(.4)
            self.assertEqual(sleeps, [.25])
            now += 24
            await fast_json._pace(.4)
            self.assertEqual(sleeps, [.25])

    async def test_bounded_wait(self):
        import weakref

        class Scheduler:
            def num_waiting_requests(self):
                return 1

        scheduler = Scheduler()
        with patch.object(fast_json, "_admission", (weakref.ref(scheduler), -10)), patch.object(
                asyncio, "sleep") as sleep:
            await fast_json._pace(.45)
            self.assertEqual(sleep.await_count, 3)
            del scheduler
            await fast_json._pace(.45)
            self.assertEqual(sleep.await_count, 3)
