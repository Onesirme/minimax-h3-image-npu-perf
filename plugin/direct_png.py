"""Optional MiniMax H3 RGB path for Omni's uncompressed PNG responses."""
import atexit
from contextvars import ContextVar
import ctypes
import fcntl
from functools import lru_cache, wraps
import hashlib
import mmap
import subprocess
import tempfile
from queue import Empty, LifoQueue
import weakref
import uuid
import os
from pathlib import Path
import runpy
import struct
from time import monotonic, perf_counter, sleep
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


@lru_cache(None)
def _library():
    src = Path(__file__).with_name('pack_rgb.c')
    try:
        cache = Path(os.environ.get("H3_PNG_CACHE") or os.environ.get("TMPDIR") or "/tmp/h3_png_cache")
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = cache / hashlib.sha256(src.read_bytes()).hexdigest() / "pack_rgb.so"
        target.parent.mkdir(mode=0o700, exist_ok=True)
        if not target.exists():
            deadline = monotonic() + 60
            with target.with_suffix(".lock").open("a") as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if monotonic() >= deadline:
                            return None
                        sleep(0.05)
                if not target.exists():
                    with tempfile.TemporaryDirectory(dir=cache) as d:
                        so = Path(d) / "pack.so"
                        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC",
                                        str(src), "-ldl", "-o", str(so)],
                                       capture_output=True, check=True, timeout=60)
                        so.replace(target)
        lib = ctypes.CDLL(str(target))
        if not lib.png_ready():
            return None
        fn = lib.pack_rgb
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]
        fn.restype = None
        fn.stored = lib.pack_png_stored
        fn.stored.argtypes = fn.argtypes
        fn.stored.restype = None
        fn.b64 = lib.encode_b64
        fn.b64.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        fn.b64.restype = None
        return fn
    except (OSError, AttributeError, subprocess.SubprocessError):
        return None


def fused(rgb):
    if os.getenv('H3_FUSED_PNG','0') != '1' or not _is_rgb(rgb) or not rgb.flags.c_contiguous:
        return None
    fn = _library()
    if fn is None:
        return None
    h,w,_ = rgb.shape
    raw = h*(3*w+1)
    size = raw+5*((raw+65534)//65535)+63
    if size > 0x7fffffff:
        return None
    output = bytearray(4*((size+2)//3))
    fn(rgb.ctypes.data,w,h,ctypes.addressof(ctypes.c_char.from_buffer(output)))
    return output.decode('ascii')


@lru_cache(maxsize=2)
def _png_buffer(h, w):
    raw = h * (3*w + 1)
    size = raw + 5*((raw + 65534)//65535) + 63
    if size > 0x7fffffff:
        raise ValueError("image exceeds single IDAT limit")
    pool = LifoQueue(maxsize=3)
    for _ in range(3):
        buf = np.empty(size, dtype=np.uint8)
        buf[::4096] = 0
        pool.put(memoryview(buf))
    return pool



_raw_b64_stash = ContextVar("h3_raw_b64", default=None)


@lru_cache(maxsize=2)
def _b64_pool(size):
    pool = LifoQueue(maxsize=3)
    for _ in range(3):
        buf = bytearray(size)
        for i in range(0, size, 4096):
            buf[i] = 0
        pool.put(buf)
    return pool


def _encode_into_slot(fn, png, stash, *, rgb=None):
    if rgb is None:
        length = len(png)
    else:
        h, w, _ = rgb.shape
        raw = h * (3 * w + 1)
        length = raw + 5 * ((raw + 65534) // 65535) + 63
        if length > 0x7fffffff:
            raise ValueError("image exceeds single IDAT limit")
    size = 4 * ((length + 2) // 3)
    pool = _b64_pool(size)
    try:
        buf = pool.get_nowait()
    except Empty:
        # A multi-image builder cannot wait for its own response to be sent.
        return None
    try:
        owner = (ctypes.c_ubyte * size).from_buffer(buf)
        # An ASGI transport can retain a slice even after send() returns.
        # Recycle only when the final exported view has gone away.
        weakref.finalize(owner, pool.put_nowait, buf)
    except BaseException:
        pool.put_nowait(buf)
        raise
    if rgb is None:
        fn.b64(ctypes.addressof(ctypes.c_ubyte.from_buffer(png)), length, ctypes.addressof(owner))
    else:
        fn(rgb.ctypes.data, w, h, ctypes.addressof(owner))
    view = memoryview(owner).cast("B").toreadonly()
    key = "__H3_RAW_" + uuid.uuid4().hex + "__"
    stash[key] = (view, view.release)
    return key


def encode_png(rgb):
    """Hold the slot through Base64. Only the independent ASCII result escapes."""
    if not _is_rgb(rgb):
        raise ValueError("expected a nonempty HWC uint8 RGB array")
    fn = _library() if rgb.flags.c_contiguous and os.getenv("H3_STORED_PNG", "1") == "1" else None
    h, w, _ = rgb.shape
    stash = _raw_b64_stash.get()
    if stash is not None and fn is not None and rgb.nbytes >= 1024 * 1024:
        key = _encode_into_slot(fn, None, stash, rgb=rgb)
        if key is not None:
            return key, perf_counter()
    pool = _png_buffer(h, w) if fn is not None else None
    png = pool.get() if pool is not None else direct_png(rgb)
    try:
        if fn is not None:
            ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(png))
            fn.stored(rgb.ctypes.data, w, h, ptr)
        packed = perf_counter()
        as_string = getattr(pybase64, "b64encode_as_string", None)
        encoded = as_string(png) if as_string else pybase64.b64encode(png).decode("ascii")
        return encoded, packed
    finally:
        if pool is not None:
            pool.put(png)


_owned_rgb = set()
# A forked worker must never reap its parent's in-flight responses.
os.register_at_fork(after_in_child=_owned_rgb.clear)


def _unlink_rgb(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        # The consumer may already have restored the image in another process.
        pass
    _owned_rgb.discard(path)


@atexit.register
def _cleanup_rgb():
    for path in _owned_rgb.copy():
        try:
            _unlink_rgb(path)
        except OSError:
            pass


def _restore_rgb(key, shape):
    path = '/dev/shm/h3_rgb_'+uuid.UUID(hex=key).hex
    try:
        with open(path,'rb') as f:
            data = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    finally:
        _unlink_rgb(path)
    print(f"[H3] rgb_shm restored /dev/shm bytes={len(data)}", flush=True)
    return _RGB(np.ndarray(shape,dtype=np.uint8,buffer=data))


def _share(a):
    key = uuid.uuid4().hex
    path = '/dev/shm/h3_rgb_'+key
    fd = os.open(path,os.O_CREAT|os.O_EXCL|os.O_RDWR,0o600)
    try:
        _owned_rgb.add(path)
        os.posix_fallocate(fd,0,a.nbytes)
        with mmap.mmap(fd,a.nbytes) as data:
            np.ndarray(a.shape,dtype=np.uint8,buffer=data)[:] = a
        return _restore_rgb,(key,a.shape)
    except BaseException:
        _unlink_rgb(path)
        raise
    finally:
        os.close(fd)


class _RGB(Image.Image):
    """Pass Omni's PIL type and size checks without copying the RGB pixels."""
    pixels = None  # Pillow unpickling bypasses __init__.

    def __init__(self, pixels):
        super().__init__()
        self._mode = "RGB"
        self._size = (pixels.shape[1], pixels.shape[0])
        self.pixels = pixels

    def __reduce_ex__(self, protocol):
        if self.pixels is not None and os.getenv('H3_RGB_SHM','1') == '1':
            try:
                return _share(self.pixels)
            except OSError:
                # _share unlinks a partial file before Pillow serializes the RGB bytes.
                pass
        return super().__reduce_ex__(protocol)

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

    if os.getenv("H3_STORED_PNG", "1") == "1" and _library() is not None:
        if os.getenv("H3_FAST_JSON") != "1":
            _png_buffer(4096, 4096)
        else:
            raw = 4096 * (3 * 4096 + 1)
            size = raw + 5 * ((raw + 65534) // 65535) + 63
            _b64_pool(4 * ((size + 2) // 3))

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
                encoded = fused(rgb)
                if encoded is not None:
                    print(f'[H3] fused_png_base64_ms={(perf_counter()-start)*1000:.3f}', flush=True)
                    return encoded
                encoded, packed = encode_png(rgb)
                print(f"[H3] direct_png size={image.size} array={int(pixels is not None)} "
                      f"png_ms={(packed-start)*1000:.3f} base64_ms={(perf_counter()-packed)*1000:.3f}", flush=True)
                return encoded
        if pixels is not None:
            image = Image.fromarray(pixels)
        return original(image, format=format, output_compression=output_compression)

    post_factory._h3_direct_png = True
    server.encode_image_base64_with_compression = encode
    pipeline.get_minimax_h3_image_post_process_func = post_factory


def patch_wait(cls):
    native = cls.should_end_admission_wait
    if os.getenv('H3_FULL_WAIT','1') != '1' or getattr(native,'_h3',False):
        return

    from dataclasses import replace

    pair_ms = int(os.getenv('H3_PAIR_WAIT_MS', '0'))
    smart = os.getenv('H3_SMART_WAIT') == '1'
    decide = getattr(cls, 'get_admission_wait_decision', None)
    if decide is not None and not smart and pair_ms > 0:
        @wraps(decide)
        def extended(self, *, now, dp_concurrent=False):
            decision = decide(self, now=now, dp_concurrent=dp_concurrent)
            if (decision.should_wait and decision.max_batch == 3 and decision.deadline is not None
                    and getattr(self, '_h3_last_full', False)):
                # The engine also uses deadline to bound its condition wait.
                # Keep it positive beyond the base window without changing the frozen decision.
                pair_deadline = now + pair_ms / 1000
                limit = replace(decision, deadline=max(decision.deadline, pair_deadline))
                self._h3_window = (limit, decision.deadline, pair_deadline)
                return limit
            return decision

        cls.get_admission_wait_decision = extended

    def should_end(self, decision, *, now, stable_since):
        if decision.deadline is None or decision.max_batch != 3:
            return native(self, decision, now=now, stable_since=stable_since)
        waiting = self.num_waiting_requests()
        if waiting >= decision.max_batch:
            self._h3_last_full = True
            return True

        window = getattr(self, '_h3_window', None)
        extended_wait = window is not None and window[0] is decision
        deadline = window[1] if extended_wait else decision.deadline
        if waiting == 2 and getattr(self, '_h3_last_full', False):
            if smart:
                self._h3_last_full = False
                return True
            if pair_ms > 0:
                if extended_wait:
                    deadline = window[2]
                else:
                    base_ms = int(os.getenv('H3_WAVE_WAIT_MS', '250'))
                    deadline += (pair_ms - base_ms) / 1000
        if now >= deadline:
            self._h3_last_full = False
            return True
        return False

    from fast_json import note_admission

    @wraps(native)
    def end(self, decision, *, now, stable_since):
        admitted = should_end(self, decision, now=now, stable_since=stable_since)
        if admitted and self.num_waiting_requests() > 0:
            note_admission(self)
        return admitted

    end._h3 = True
    cls.should_end_admission_wait = end


if __name__ == "__main__":
    # Install before Omni captures the model-specific postprocessor.
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image
    from vllm_omni.entrypoints.openai import api_server

    from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler
    from shm_ring import install_shm_ring
    install_shm_ring()
    patch_wait(RequestScheduler)
    from direct_png import install as install_png
    install_png(pipeline_minimax_h3_image, api_server)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "serve.py"), run_name="__main__")
