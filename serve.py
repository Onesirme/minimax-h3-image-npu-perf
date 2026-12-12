"""Run the stock CLI, with a local compatibility listener for the A3 recipe."""
import functools
import os
import socket


def also_local(server_cls, primary, alternate):
    original = server_cls.serve

    @functools.wraps(original)
    async def serve(self, sockets=None):
        if not sockets or not any(s.family == socket.AF_INET and s.getsockname()[1] == primary
                                  for s in sockets):
            return await original(self, sockets=sockets)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as extra:
            try:
                extra.bind(("127.0.0.1", alternate))
                extra.setblocking(False)
            except OSError as exc:
                print(f"[H3] local secondary port unavailable: {exc}", flush=True)
                return await original(self, sockets=sockets)
            print(f"[H3] same ASGI app on loopback:{alternate}", flush=True)
            return await original(self, sockets=[*sockets, extra])

    server_cls.serve = serve


if __name__ == "__main__":
    import uvicorn
    from vllm_omni.entrypoints.cli.main import main

    if os.environ.get("H3_RECIPE_PORT") == "1":
        also_local(uvicorn.Server, 8000, 18089)
    main()
