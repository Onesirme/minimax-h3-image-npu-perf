"""Make the single-model Images API accept the names advertised by /v1/models."""
import json
import os
import sys


class ImageModelAlias:
    def __init__(self, app):
        self.app = app
        if os.getenv("H3_FAST_JSON") == "1" or os.getenv("H3_ASYNC_POSTPROC") == "1":
            from fast_json import install

            install(sys.modules.get("vllm_omni.entrypoints.openai.api_server"))

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"].rstrip("/") != "/v1/images/generations"):
            return await self.app(scope, receive, send)

        # Mirror Omni's _get_engine_and_model lookup. Never route to a different
        # checkpoint or replace an unknown model with a default.
        serving = getattr(scope["app"].state, "openai_serving_models", None)
        paths = getattr(serving, "base_model_paths", None)
        if not paths:
            return await self.app(scope, receive, send)
        primary = paths[0]
        aliases = {p.name.rstrip("/").casefold() for p in paths if p.model_path == primary.model_path}

        chunks = []
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunks.append(event.get("body", b""))
            if not event.get("more_body", False):
                break
        body = b"".join(chunks)
        try:
            data = json.loads(body)
        except (ValueError, UnicodeError):
            data = None
        name = data.get("model") if isinstance(data, dict) else None
        if isinstance(name, str) and name != primary.name and name.rstrip("/").casefold() in aliases:
            data["model"] = primary.name
            body = json.dumps(data, separators=(",", ":")).encode()
            headers = [(k, v) for k, v in scope["headers"] if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            scope = dict(scope, headers=headers)

        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)
