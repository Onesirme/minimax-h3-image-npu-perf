"""Fast JSON for the Omni image generation builder only."""
from functools import wraps
import os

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


def install(server):
    # The builder is used only by POST /v1/images/generations. The shared
    # _image_json_response helper also serves edits, so leave it untouched.
    build = getattr(server, "_build_image_generation_response", None)
    if not build or getattr(build, "_h3_fast_json", False):
        return

    @wraps(build)
    def wrapped(*args, **kwargs):
        result = build(*args, **kwargs)
        if os.getenv("H3_FAST_JSON") != "1":
            return result
        encoded = serialize(result, server.ImageGenerationResponse, server.ImageData)
        if encoded is not result:
            print(f"[H3] fast_json images={len(result.data)} bytes={len(encoded.body)}", flush=True)
        return encoded

    wrapped._h3_fast_json = True
    server._build_image_generation_response = wrapped
