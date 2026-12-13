"""Fast JSON for the Omni image generation builder only."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial, wraps
import os
from pathlib import Path
from time import perf_counter

from starlette.responses import Response

try:
    import orjson
except ImportError:
    orjson = None


_RESPONSE = {"created", "data", "output_format", "size", "cot_output", "metrics", "usage"}
_IMAGE = {"b64_json", "url", "revised_prompt"}


def _known(obj, model, allowed):
    return (type(obj) is model and not obj.model_extra
            and model.model_fields.keys() <= allowed and vars(obj).keys() <= allowed)


def _valid(value):
    return type(value) is str and bool(value) and value.isascii()


def serialize(response, model, image):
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
        return Response(content=orjson.dumps(payload), media_type="application/json")
    except (TypeError, ValueError, OverflowError):
        return response


def _workers():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if cpus <= 2:
        return 1
    # A pod may have a tighter CFS quota than its allowed CPU mask.
    root = Path("/sys/fs/cgroup")
    try:
        if (root / "cpu.max").exists():
            quota, period = (root / "cpu.max").read_text().split()
        else:
            quota = (root / "cpu/cpu.cfs_quota_us").read_text()
            period = (root / "cpu/cpu.cfs_period_us").read_text()
        if quota != "max" and 0 < int(quota) <= 2 * int(period):
            return 1
    except (OSError, ValueError):
        pass
    return 2


class _Postprocess(Response):
    """Defer the synchronous Omni response builder until ASGI can await it."""

    def __init__(self, pool, render_image):
        super().__init__()
        self.pool = pool
        self.render_image = render_image

    async def __call__(self, scope, receive, send):
        render_image, self.render_image = self.render_image, None
        response = await asyncio.get_running_loop().run_in_executor(self.pool, render_image)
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
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-post")
        print(f"[H3] async_postproc workers={workers}", flush=True)

    def render(*args, **kwargs):
        result = build(*args, **kwargs)
        if os.getenv("H3_FAST_JSON") != "1":
            return result
        start = perf_counter()
        encoded = serialize(result, server.ImageGenerationResponse, server.ImageData)
        if encoded is not result:
            print(f"[H3] fast_json images={len(result.data)} bytes={len(encoded.body)} "
                  f"json_ms={(perf_counter()-start)*1000:.3f}", flush=True)
        return encoded

    def render_response(*args, **kwargs):
        # The stock JSON helper passes already encoded responses through.
        return server._image_json_response(render(*args, **kwargs))

    @wraps(build)
    def wrapped(*args, **kwargs):
        request = kwargs.get("request")
        if (pool is not None and getattr(request, "response_format", None) == "b64_json"
                and (request.output_format or "png") == "png"):
            return _Postprocess(pool, partial(render_response, *args, **kwargs))
        return render(*args, **kwargs)

    wrapped._h3_fast_json = True
    server._build_image_generation_response = wrapped
