"""Fast JSON for the Omni image generation builder only."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial, wraps
import os
import weakref
from pathlib import Path
from time import perf_counter

from starlette.responses import Response

try:
    import orjson
except ImportError:
    orjson = None


_RESPONSE = {"created", "data", "output_format", "size", "cot_output", "metrics", "usage"}
_IMAGE = {"b64_json", "url", "revised_prompt"}


def _release(stash):
    while stash:
        _, (_, release) = stash.popitem()
        release()


def _restore(result, stash):
    data = result.get("data") if isinstance(result, dict) else getattr(result, "data", None)
    for item in data or ():
        key = item.get("b64_json") if isinstance(item, dict) else getattr(item, "b64_json", None)
        if type(key) is str and key in stash:
            value = str(stash[key][0], "ascii")
            if isinstance(item, dict):
                item["b64_json"] = value
            else:
                item.b64_json = value


class _Framed(Response):
    def __init__(self, parts, stash):
        super().__init__(media_type="application/json")
        self.headers["content-length"] = str(sum(map(len, parts)))
        self.parts = parts
        self.stash = stash

    def close(self):
        self.parts.clear()
        _release(self.stash)

    async def __call__(self, scope, receive, send):
        try:
            await send({"type": "http.response.start", "status": self.status_code,
                        "headers": self.raw_headers})
            try:
                limit = int(os.getenv("H3_FAST_JSON_CHUNK_BYTES", "4194304"))
            except ValueError:
                limit = 0
            for i, part in enumerate(self.parts):
                more = i + 1 < len(self.parts)
                # The transport can retain a child view after send returns.
                if isinstance(part, memoryview) and 0 < limit < len(part):
                    for start in range(0, len(part), limit):
                        end = start + limit
                        await send({"type": "http.response.body", "body": part[start:end],
                                    "more_body": more or end < len(part)})
                else:
                    await send({"type": "http.response.body",
                                "body": part[:] if isinstance(part, memoryview) else part,
                                "more_body": more})
        finally:
            self.close()
        if self.background is not None:
            await self.background()


def _frame(payload, stash):
    keys = [item["b64_json"] for item in payload["data"]]
    if len(keys) != len(stash) or set(keys) != stash.keys():
        return None
    meta = orjson.dumps(payload)
    parts = []
    pos = 0
    for key in keys:
        marker = b'"' + key.encode("ascii") + b'"'
        start = meta.find(marker, pos)
        if start < 0 or meta.count(marker) != 1:
            return None
        parts.extend((meta[pos:start + 1], stash[key][0]))
        pos = start + len(marker) - 1
    parts.append(meta[pos:])
    return _Framed(parts, stash)



def _known(obj, model, allowed):
    return (type(obj) is model and not obj.model_extra
            and model.model_fields.keys() <= allowed and vars(obj).keys() <= allowed)


def _valid(value):
    return type(value) is str and bool(value) and value.isascii()


def serialize(response, model, image, stash=None):
    """Pass unrecognized schemas and file responses back to the native handler."""
    if (orjson is None or not _known(response, model, _RESPONSE)
            or type(response.created) is not int or type(response.data) is not list or not response.data):
        return response
    try:
        # Convert metadata using Omni's exact JSON mode, without an extra
        # Pydantic UTF-8 round trip for the large, already encoded strings.
        payload = response.model_dump(mode="json", exclude={"data"})
        payload["data"] = []
        for item in response.data:
            if not _known(item, image, _IMAGE) or item.url is not None or not _valid(item.b64_json):
                return response
            fields = item.model_dump(mode="json", exclude={"b64_json"})
            fields["b64_json"] = item.b64_json
            payload["data"].append(fields)
        if stash:
            framed = _frame(payload, stash)
            return response if framed is None else framed
        return Response(content=orjson.dumps(payload), media_type="application/json")
    except (TypeError, ValueError, OverflowError):
        return response


def _cpu_quota(path):
    try:
        quota, period = path.read_text().split()
        if quota != "max" and int(quota) > 0 and int(period) > 0:
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return None


def _effective_cpus():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    root = Path("/sys/fs/cgroup")
    levels = [root]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                rel = Path(line[4:])
                if not rel.is_absolute() and ".." not in rel.parts:
                    for part in rel.parts:
                        levels.append(levels[-1] / part)
                break
    except OSError:
        pass
    for level in levels:
        limit = _cpu_quota(level / "cpu.max")
        if limit is not None:
            cpus = min(cpus, limit)
    try:
        quota = int((root / "cpu/cpu.cfs_quota_us").read_text())
        period = int((root / "cpu/cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            cpus = min(cpus, max(1, quota // period))
    except (OSError, ValueError):
        pass
    return cpus


def _workers():
    override = os.getenv("H3_POSTPROC_WORKERS")
    if override:
        return max(1, int(override))
    cpus = _effective_cpus()
    if cpus <= 2:
        return 1
    if cpus == 3:
        return 2
    wave = int(os.getenv("H3_WAVE", "2"))
    return min(max(2, wave), max(2, cpus // 2))


# The scheduler and the ASGI loop run in different threads of the API server.
# Publish the weak reference and timestamp together.
_admission = None


def note_admission(scheduler):
    global _admission
    _admission = (weakref.ref(scheduler), perf_counter())


async def _pace(pace_s):
    if not pace_s or _admission is None:
        return
    ref, admitted = _admission
    scheduler = ref()
    if scheduler is None:
        return
    # A result can arrive just before the scheduler admits the next wave.
    for _ in range(3):
        if scheduler.num_waiting_requests() == 0 or 0 <= perf_counter() - admitted < pace_s:
            break
        await asyncio.sleep(0.02)
        ref, admitted = _admission
        if ref() is not scheduler:
            return
    elapsed = perf_counter() - admitted
    if 0 <= elapsed < pace_s:
        await asyncio.sleep(pace_s - elapsed)


class _Postprocess(Response):
    """Defer the synchronous Omni response builder until ASGI can await it."""

    def __init__(self, pool, render_image, pace_s=0):
        super().__init__()
        self.pace_s = pace_s
        self.pool = pool
        self.render_image = render_image

    async def __call__(self, scope, receive, send):
        render_image, self.render_image = self.render_image, None
        await _pace(self.pace_s)
        future = asyncio.get_running_loop().run_in_executor(self.pool, render_image)
        try:
            response = await asyncio.shield(future)
        except asyncio.CancelledError:
            def discard(done):
                if not done.cancelled() and done.exception() is None:
                    value = done.result()
                    if isinstance(value, _Framed):
                        value.close()
            future.add_done_callback(discard)
            raise
        del render_image
        response.raw_headers.extend(h for h in self.raw_headers if h[0] != b"content-length")
        if self.background is not None:
            response.background = self.background
        await response(scope, receive, send)


def install(server):
    # The builder is used only by POST /v1/images/generations. The shared
    # _image_json_response helper also serves edits, so leave it untouched.
    build = getattr(server, "_build_image_generation_response", None)
    if not build or getattr(build, "_h3_fast_json", False):
        return

    pool = None
    if os.getenv("H3_ASYNC_POSTPROC") == "1":
        workers = _workers()
        # On one CPU, leave the next wave time to tokenize, generate noise
        # and start DiT (325–348 ms from admission for two or three images).
        pace_s = int(os.getenv("H3_POSTPROC_PACE_MS", "400")) / 1000 if workers == 1 else 0
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-post")
        print(f"[H3] async_postproc workers={workers} pace_ms={pace_s * 1000:.0f}", flush=True)

    def render(*args, **kwargs):
        if os.getenv("H3_FAST_JSON") != "1" or orjson is None:
            return build(*args, **kwargs)
        if __package__:
            from .direct_png import _raw_b64_stash
        else:
            from direct_png import _raw_b64_stash
        stash = {}
        try:
            token = _raw_b64_stash.set(stash)
            try:
                result = build(*args, **kwargs)
            finally:
                _raw_b64_stash.reset(token)
            start = perf_counter()
            encoded = serialize(result, server.ImageGenerationResponse, server.ImageData, stash)
            if encoded is result:
                if stash:
                    _restore(result, stash)
                return result
            print(f"[H3] fast_json images={len(result.data)} bytes={encoded.headers['content-length']} "
                  f"json_ms={(perf_counter()-start)*1000:.3f}", flush=True)
            if isinstance(encoded, _Framed):
                stash = {}
            return encoded
        finally:
            _release(stash)

    def render_response(*args, **kwargs):
        # The stock JSON helper passes already encoded responses through.
        return server._image_json_response(render(*args, **kwargs))

    @wraps(build)
    def wrapped(*args, **kwargs):
        request = kwargs.get("request")
        if (pool is not None and getattr(request, "response_format", None) == "b64_json"
                and (request.output_format or "png") == "png"):
            return _Postprocess(pool, partial(render_response, *args, **kwargs), pace_s)
        return render(*args, **kwargs)

    wrapped._h3_fast_json = True
    server._build_image_generation_response = wrapped
