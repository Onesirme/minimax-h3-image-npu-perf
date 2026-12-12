"""Local transport check against a tiny ASGI app without model dependencies."""
import asyncio
import io
import socket
import sys
import unittest
from pathlib import Path

from PIL import Image
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import also_local
from smoke import request, validate


class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_two_ports(self):
        class Server(uvicorn.Server):
            pass

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b'{"running":true}'})

        with socket.socket() as primary:
            primary.bind(("127.0.0.1", 0))
            port = primary.getsockname()[1]
            with socket.socket() as tmp:
                tmp.bind(("127.0.0.1", 0))
                other = tmp.getsockname()[1]
            also_local(Server, port, other)
            srv = Server(uvicorn.Config(app, lifespan="off", log_level="error"))
            task = asyncio.create_task(srv.serve(sockets=[primary]))
            try:
                async with asyncio.timeout(10):
                    while not srv.started and not task.done():
                        await asyncio.sleep(0.01)
                self.assertTrue(srv.started)
                for n in (port, other):
                    reply = await asyncio.to_thread(request, f"http://127.0.0.1:{n}/health")
                    self.assertEqual(reply, {"running": True})
            finally:
                srv.should_exit = True
                await task

    def test_png(self):
        for size, fmt, valid in [(4096, "PNG", True), (512, "PNG", False), (4096, "JPEG", False)]:
            buf = io.BytesIO()
            Image.new("RGB", (size, size)).save(buf, fmt)
            if valid:
                validate(buf.getvalue())
            else:
                with self.assertRaises(ValueError):
                    validate(buf.getvalue())


if __name__ == "__main__":
    unittest.main()
