import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from h3_alias import ImageModelAlias


class AliasTest(unittest.IsolatedAsyncioTestCase):
    async def forward(self, body, path="/v1/images/generations"):
        models = NS(base_model_paths=[NS(name="/weights/h3", model_path="/weights/h3"),
                                       NS(name="MiniMax-H3-Image", model_path="/weights/h3"),
                                       NS(name="other", model_path="/weights/other")])
        scope = dict(type="http", method="POST", path=path,
                     app=NS(state=NS(openai_serving_models=models)),
                     headers=[(b"content-length", str(len(body)).encode())])
        receive = AsyncMock(side_effect=[
            dict(type="http.request", body=body[:8], more_body=True),
            dict(type="http.request", body=body[8:]),
            dict(type="http.disconnect"),
        ])

        async def endpoint(scope, receive, send):
            data = b""
            while True:
                event = await receive()
                data += event["body"]
                if not event.get("more_body"):
                    break
            self.assertEqual(len(data), int(dict(scope["headers"])[b"content-length"]))
            self.assertEqual((await receive())["type"], "http.disconnect")
            return data

        return await ImageModelAlias(endpoint)(scope, receive, None)

    async def test_parameters_preserved(self):
        payload = dict(model="minimax-h3-image/", prompt="雨后", seed=42,
                       size="4096x4096", n=1, num_inference_steps=6,
                       guidance_scale=1, extra_params={"untouched": True})
        result = await self.forward(json.dumps(payload, ensure_ascii=False).encode())
        self.assertEqual(json.loads(result), dict(payload, model="/weights/h3"))

    async def test_no_fallback(self):
        for name in ("other", "unknown", "auto", None, "/weights/h3"):
            body = json.dumps(dict(model=name, prompt="test")).encode()
            self.assertEqual(await self.forward(body), body)
        for body in (b'{"prompt":"x"}', b"bad json", b"[]"):
            self.assertEqual(await self.forward(body), body)

    async def test_other_routes(self):
        body = b'{"model":"MiniMax-H3-Image"}'
        self.assertEqual(await self.forward(body, "/v1/chat/completions"), body)
