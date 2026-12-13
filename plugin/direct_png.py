"""Optional MiniMax H3 RGB path for Omni's uncompressed PNG responses."""
from contextvars import ContextVar
import ctypes
from functools import wraps
import os
from pathlib import Path
import runpy
import struct
from time import perf_counter
import zlib

import numpy as np
from PIL import Image

try:
    import pybase64
except ImportError:
    import base64 as pybase64


def _checksum(name, initial, fallback):
    """Use the system libdeflate when available. Both inputs are writable byte views."""
    try:
        fn = getattr(ctypes.CDLL("libdeflate.so.0"), name)
    except (OSError, AttributeError):
        return fallback
    fn.argtypes = (ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t)
    fn.restype = ctypes.c_uint32

    def checksum(data):
        first = ctypes.c_ubyte.from_buffer(data)
        return fn(initial, ctypes.byref(first), data.nbytes)

    return checksum


_adler32 = _checksum("libdeflate_adler32", 1, zlib.adler32)
_crc32 = _checksum("libdeflate_crc32", 0, zlib.crc32)


def _is_rgb(array):
    return (isinstance(array, np.ndarray) and array.dtype == np.uint8 and array.ndim == 3
            and array.shape[2] == 3 and min(array.shape[:2]) > 0)


def direct_png(rgb):
    """Filter 0, one IDAT, zlib stored blocks. Write into the final buffer."""
    if not _is_rgb(rgb):
        raise ValueError("expected a nonempty HWC uint8 RGB array")

    h, w, _ = rgb.shape
    scan = np.empty((h, 1 + 3 * w), dtype=np.uint8)
    scan[:, 0] = 0
    scan[:, 1:] = rgb.reshape(h, -1)
    raw = memoryview(scan).cast("B")
    size = 2 + len(raw) + 5 * ((len(raw) + 65534) // 65535) + 4
    if size > 0x7fffffff:
        raise ValueError("image exceeds single IDAT limit")
    buf = memoryview(bytearray(8 + 25 + 12 + size + 12))
    buf[:8] = b"\x89PNG\r\n\x1a\n"
    struct.pack_into(">I4sIIBBBBB", buf, 8, 13, b"IHDR", w, h, 8, 2, 0, 0, 0)
    struct.pack_into(">I", buf, 29, zlib.crc32(buf[12:29]))
    struct.pack_into(">I4sBB", buf, 33, size, b"IDAT", 0x78, 1)
    pos = 43
    for start in range(0, len(raw), 65535):
        n = min(65535, len(raw) - start)
        struct.pack_into("<BHH", buf, pos, start + n == len(raw), n, n ^ 65535)
        buf[pos + 5:pos + 5 + n] = raw[start:start + n]
        pos += n + 5
    struct.pack_into(">I", buf, pos, _adler32(raw))
    struct.pack_into(">II4sI", buf, pos + 4, _crc32(buf[37:pos + 4]), 0, b"IEND", zlib.crc32(b"IEND"))
    return buf


class _RGB(Image.Image):
    """Pass Omni's PIL type and size checks without copying the RGB pixels."""
    def __init__(self, pixels):
        super().__init__()
        self._mode = "RGB"
        self._size = (pixels.shape[1], pixels.shape[0])
        self.pixels = pixels

    def load(self):
        # Non-direct consumers get the ordinary Pillow image on first use.
        if self.pixels is not None:
            self.im = Image.fromarray(self.pixels).im
            self.pixels = None
        return super().load()


def install(pipeline, server):
    if os.getenv("H3_DIRECT_PNG", "0") != "1":
        return
    factory = getattr(pipeline, "get_minimax_h3_image_post_process_func", None)
    original = getattr(server, "encode_image_base64_with_compression", None)
    if not callable(factory) or not callable(original) or getattr(factory, "_h3_direct_png", False):
        return

    @wraps(factory)
    def post_factory(config):
        import torch
        native = factory(config)

        @wraps(native)
        def post(images, output_type="pil"):
            if (output_type == "pil" and os.getenv("H3_DIRECT_PNG") == "1"
                    and isinstance(images, torch.Tensor) and images.dtype == torch.uint8
                    and images.ndim == 4 and images.shape[-1] == 3):
                arrays = native(images, output_type="np")
                if isinstance(arrays, np.ndarray) and arrays.ndim == 4 and all(_is_rgb(a) for a in arrays):
                    return [_RGB(a) for a in arrays]
            return native(images, output_type=output_type)

        return post

    # The encoder is shared with edits. Only generation may use direct PNG.
    generation = ContextVar("h3_png_generation", default=False)
    build = server._build_image_generation_response

    @wraps(build)
    def generate(*args, **kwargs):
        token = generation.set(True)
        try:
            return build(*args, **kwargs)
        finally:
            generation.reset(token)

    server._build_image_generation_response = generate

    @wraps(original)
    def encode(image, format="png", output_compression=100):
        pixels = image.pixels if isinstance(image, _RGB) else None
        if (generation.get() and os.getenv("H3_DIRECT_PNG") == "1" and format == "png"
                and output_compression in (99, 100) and isinstance(image, Image.Image)
                and image.mode == "RGB"):
            # An IPC boundary may have materialized the ordinary Pillow image.
            start = perf_counter()
            rgb = pixels if pixels is not None else np.asarray(image)
            if _is_rgb(rgb):
                png = direct_png(rgb)
                packed = perf_counter()
                encoded = pybase64.b64encode(png).decode("ascii")
                print(f"[H3] direct_png size={image.size} array={int(pixels is not None)} "
                      f"png_ms={(packed-start)*1000:.3f} base64_ms={(perf_counter()-packed)*1000:.3f}", flush=True)
                return encoded
        if pixels is not None:
            image = Image.fromarray(pixels)
        return original(image, format=format, output_compression=output_compression)

    post_factory._h3_direct_png = True
    server.encode_image_base64_with_compression = encode
    pipeline.get_minimax_h3_image_post_process_func = post_factory


if __name__ == "__main__":
    # Install before Omni captures the model-specific postprocessor.
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image
    from vllm_omni.entrypoints.openai import api_server

    from direct_png import install as install_png
    install_png(pipeline_minimax_h3_image, api_server)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "serve.py"), run_name="__main__")
