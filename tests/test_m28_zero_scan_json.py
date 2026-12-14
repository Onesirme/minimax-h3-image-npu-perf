import asyncio
import base64
import http.client
import io
import json
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import direct_png as png
import fast_json as fast


class Item(BaseModel):
    b64_json: str
    url: str | None = None
    revised_prompt: str = '中文 "test"'


class Result(BaseModel):
    created: int = 1
    data: list[Item]


def builder():
    def build(frames, url=None):
        return Result(data=[Item(b64_json=png.encode_png(x)[0], url=url) for x in frames])

    server = SimpleNamespace(_build_image_generation_response=build,
                             ImageGenerationResponse=Result, ImageData=Item)
    fast.install(server)
    return server._build_image_generation_response


@pytest.fixture
def render(monkeypatch):
    for key in ("H3_FAST_JSON", "H3_STORED_PNG"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("H3_ASYNC_POSTPROC", "0")
    return builder()


def rgb(n=640):
    return np.random.default_rng(13).integers(256, size=(n, n, 3), dtype=np.uint8)


def check(body, length, frames):
    assert len(body) == int(length)
    obj = json.loads(body)
    assert len(obj["data"]) == len(frames)
    for row, x in zip(obj["data"], frames):
        raw = base64.b64decode(row["b64_json"], validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            assert np.array_equal(np.asarray(im), x)
        assert row["revised_prompt"] == '中文 "test"'


async def collect(response):
    parts = []
    async def send(message):
        if "body" in message:
            parts.append(bytes(message["body"]))
    await response({"type": "http"}, None, send)
    return b"".join(parts)


def test_standalone():
    x = rgb()
    value, _ = png.encode_png(x)
    assert type(value) is str and value.isascii()
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(value)))), x)


def test_4k(render):
    x = rgb(4096)
    response = render([x])
    assert isinstance(response, fast._Framed)
    body = asyncio.run(collect(response))
    check(body, response.headers["content-length"], [x])
    assert body == fast.serialize(Result(data=[Item(b64_json=png.encode_png(x)[0])]), Result, Item).body


def test_multi_testclient(render):
    frames = [rgb(), 255 - rgb()]
    app = FastAPI()

    @app.get("/")
    async def route():
        return render(frames)

    with TestClient(app) as client:
        response = client.get("/")
        check(response.content, response.headers["content-length"], frames)


def test_url_and_exhaustion(render):
    x = rgb()
    for result in (render([x], "https://example.org"), render([x, x, x, x])):
        assert type(result) is Result
        assert all(item.b64_json == png.encode_png(x)[0] for item in result.data)


@pytest.mark.parametrize("error", [ConnectionResetError, asyncio.CancelledError])
def test_release(render, error):
    x = rgb()
    pool = png._b64_pool(len(png.encode_png(x)[0]))
    response = render([x, x, x])
    assert len(response.stash) == 3
    assert pool.empty()

    async def fail(message):
        if isinstance(message.get("body"), memoryview):
            raise error()

    with pytest.raises(error) as exc_info:
        asyncio.run(response({"type": "http"}, None, fail))
    exc_info.value.__traceback__ = None
    del exc_info
    import gc
    gc.collect()
    assert not response.stash
    assert pool.qsize() == 3


def test_uvicorn(render):
    x = rgb()
    app = FastAPI()

    @app.get("/")
    async def route():
        return render([x])

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(500):
                if server.started:
                    break
                time.sleep(.01)
            assert server.started
            client = http.client.HTTPConnection(*sock.getsockname(), timeout=15)
            try:
                client.request("GET", "/")
                response = client.getresponse()
                check(response.read(), response.getheader("Content-Length"), [x])
            finally:
                client.close()
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


def _admission(monkeypatch, smart=False):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Decision:
        deadline: float
        max_batch: int = 3
        should_wait: bool = True

    class Scheduler:
        def get_admission_wait_decision(self, *, now, dp_concurrent=False):
            return Decision(now + .250)

        def should_end_admission_wait(self, decision, *, now, stable_since):
            raise AssertionError('unexpected native fallback')

        def num_waiting_requests(self):
            return self.count

        def poll(self, decision, count, now):
            self.count = count
            return self.should_end_admission_wait(decision, now=now, stable_since=0)

    monkeypatch.setenv('H3_FULL_WAIT', '1')
    monkeypatch.setenv('H3_SMART_WAIT', '1' if smart else '0')
    monkeypatch.setenv('H3_PAIR_WAIT_MS', '750')
    png.patch_wait(Scheduler)
    return Scheduler()


def test_full_immediate(monkeypatch):
    s = _admission(monkeypatch)
    assert s.poll(s.get_admission_wait_decision(now=0), 3, 0)
    assert s._h3_last_full


def test_solo_after_full(monkeypatch):
    s = _admission(monkeypatch)
    s._h3_last_full = True
    d = s.get_admission_wait_decision(now=0)
    assert not s.poll(d, 1, .249)
    assert s.poll(d, 1, .250)


def test_pair_then_full(monkeypatch):
    s = _admission(monkeypatch)
    s._h3_last_full = True
    d = s.get_admission_wait_decision(now=10)
    assert d.deadline == 10.750
    assert not s.poll(d, 2, 10.250)
    assert not s.poll(d, 2, 10.449)
    assert s.poll(d, 3, 10.450)
    assert s._h3_last_full


def test_pair_timeout_once(monkeypatch):
    s = _admission(monkeypatch)
    s._h3_last_full = True
    d = s.get_admission_wait_decision(now=0)
    assert not s.poll(d, 2, .749)
    assert s.poll(d, 2, .750)
    assert not s._h3_last_full
    d = s.get_admission_wait_decision(now=1)
    assert not s.poll(d, 2, 1.249)
    assert s.poll(d, 2, 1.250)


def test_smart_wait_override(monkeypatch):
    s = _admission(monkeypatch, smart=True)
    s._h3_last_full = True
    assert s.poll(s.get_admission_wait_decision(now=0), 2, 0)
    assert not s._h3_last_full


def test_raw_part_slice_shares_storage():
    part = memoryview(bytearray(67119803)).toreadonly()
    chunk = part[:]
    assert isinstance(chunk, memoryview)
    assert chunk.obj is part.obj


def test_three_png_and_b64_slots(render):
    import gc

    pool = png._png_buffer(640, 640)
    slots = [pool.get_nowait() for _ in range(3)]
    stash = {}
    try:
        assert pool.empty() and len({id(slot.obj) for slot in slots}) == 3
        b64 = png._b64_pool(4 * ((len(slots[0]) + 2) // 3))
        assert b64.qsize() == 3
        for slot in slots:
            slot[:] = bytes(len(slot))
            assert png._encode_into_slot(png._library(), slot, stash) in stash
        assert len(stash) == 3 and b64.empty()
        held = next(iter(stash.values()))[0][:1]
        fast._release(stash)
        gc.collect()
        assert b64.qsize() == 2
        held.release()
        gc.collect()
        assert b64.qsize() == 3
    finally:
        fast._release(stash)
        for slot in slots:
            pool.put_nowait(slot)
    assert pool.qsize() == 3
