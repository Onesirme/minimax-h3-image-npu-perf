"""Persistent pre-faulted POSIX /dev/shm ring to eliminate per-image page faults on CPU 0."""
import atexit
from contextlib import contextmanager
import fcntl
import os
import shutil
import struct
import threading
import weakref
from multiprocessing import shared_memory
import numpy as np

_LOCK = threading.RLock()
_SLOTS = 12
_SLOT_BYTES = 64 * 1024 * 1024  # 64 MiB (> 48 MiB 4K RGB)
# Each slot ends with (generation, readers). -1 reserves an in-flight send.
_HEADER = struct.Struct("=Qq")
_SEND_RING = None
_SEND_IDX = 0
_RECV_CACHE = {}
_INSTALLED = False


def _cleanup_send():
    global _SEND_RING
    ring = _SEND_RING
    _SEND_RING = None
    _dispose(ring or ())


def _dispose(ring):
    for shm in ring:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass


def _cleanup_recv():
    for shm in list(_RECV_CACHE.values()):
        try:
            shm.close()
        except Exception:
            pass
    _RECV_CACHE.clear()


def _ensure_send_ring():
    global _SEND_RING
    if _SEND_RING is not None:
        return _SEND_RING
    ring = []
    pid = os.getpid()
    size = _SLOT_BYTES + _HEADER.size
    try:
        if shutil.disk_usage("/dev/shm").free < 1.5 * _SLOTS * size:
            return None
        for _ in range(_SLOTS):
            shm = shared_memory.SharedMemory(create=True, size=size)
            ring.append(shm)
            # Reserve tmpfs space before touching pages, even if another sender
            # allocated concurrently after the free-space check.
            os.posix_fallocate(shm._fd, 0, size)
            shm.buf[:_SLOT_BYTES:4096] = bytes((_SLOT_BYTES + 4095) // 4096)
            _HEADER.pack_into(shm.buf, _SLOT_BYTES, 0, 0)
    except (OSError, MemoryError):
        _dispose(ring)
        return None
    _SEND_RING = ring
    atexit.register(_cleanup_send)
    print(f"[H3] shm_ring initialized slots={_SLOTS} slot_mib={_SLOT_BYTES // (1024*1024)} pid={pid}", flush=True)
    return ring


@contextmanager
def _slot_lock(shm):
    # Threads share a file description. flock also covers other processes.
    with _LOCK:
        fcntl.flock(shm._fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(shm._fd, fcntl.LOCK_UN)


def _reserve():
    global _SEND_IDX
    with _LOCK:
        ring = _ensure_send_ring()
        for _ in ring or ():
            shm = ring[_SEND_IDX]
            _SEND_IDX = (_SEND_IDX + 1) % len(ring)
            with _slot_lock(shm):
                generation, readers = _HEADER.unpack_from(shm.buf, _SLOT_BYTES)
                if readers == 0:
                    _HEADER.pack_into(shm.buf, _SLOT_BYTES, generation + 1, -1)
                    return shm, generation + 1
    return None


def _release(shm, generation, cancelled=False):
    # A weakref finalizer can run after receiver teardown closed the mapping.
    try:
        with _slot_lock(shm):
            buf = shm.buf
            if buf is None:
                return
            current, readers = _HEADER.unpack_from(buf, _SLOT_BYTES)
            if current == generation and (readers == -1 if cancelled else readers > 0):
                _HEADER.pack_into(buf, _SLOT_BYTES, current, 0 if cancelled else readers - 1)
    except (ValueError, OSError):
        if shm.buf is not None:
            raise


def _receiver(name):
    with _LOCK:
        shm = _RECV_CACHE.get(name)
        if shm is None:
            shm = shared_memory.SharedMemory(name=name)
            if not _RECV_CACHE:
                atexit.register(_cleanup_recv)
            _RECV_CACHE[name] = shm
        return shm


def install_shm_ring():
    global _INSTALLED
    if _INSTALLED or os.getenv("H3_SHM_RING", "0") != "1":
        return
    try:
        from vllm_omni.diffusion import ipc as _ipc
    except Exception:
        return
    if getattr(_ipc, "_h3_shm_ring_installed", False):
        _INSTALLED = True
        return

    orig_to = _ipc._array_to_shm
    orig_from = _ipc._array_from_shm
    orig_unlink = getattr(_ipc, "_unlink_shm_handle", None)

    def _ring_array_to_shm(array: np.ndarray):
        if array.dtype.hasobject:
            return orig_to(array)
        arr = np.ascontiguousarray(array)
        nbytes = arr.nbytes
        if nbytes < 1024 * 1024 or nbytes > _SLOT_BYTES:
            return orig_to(arr)
        slot = _reserve()
        if slot is None:
            return orig_to(arr)
        shm, generation = slot
        try:
            dst = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf[:nbytes])
            np.copyto(dst, arr)
        except BaseException:
            _release(shm, generation, cancelled=True)
            raise
        return {
            "__h3_ring__": True,
            "generation": generation,
            "name": shm.name,
            "shape": list(arr.shape),
            "numpy_dtype": str(arr.dtype),
            "nbytes": nbytes,
        }

    def _ring_array_from_shm(handle):
        if not handle.get("__h3_ring__"):
            return orig_from(handle)
        shm = _receiver(handle["name"])
        generation = handle["generation"]
        with _slot_lock(shm):
            current, readers = _HEADER.unpack_from(shm.buf, _SLOT_BYTES)
            if current != generation or readers == 0:
                raise ValueError("expired shared memory ring handle")
            array = np.ndarray(handle["shape"], dtype=np.dtype(handle["numpy_dtype"]),
                               buffer=shm.buf[:handle["nbytes"]])
            _HEADER.pack_into(shm.buf, _SLOT_BYTES, current, max(0, readers) + 1)
        # Slices and torch.from_numpy retain this root ndarray.
        weakref.finalize(array, _release, shm, generation)
        return array

    def _ring_unlink(handle):
        if handle.get("__h3_ring__"):
            _release(_receiver(handle["name"]), handle["generation"], cancelled=True)
            return
        if orig_unlink is not None:
            return orig_unlink(handle)

    _ipc._array_to_shm = _ring_array_to_shm
    _ipc._array_from_shm = _ring_array_from_shm
    if orig_unlink is not None:
        _ipc._unlink_shm_handle = _ring_unlink
    _ipc._h3_shm_ring_installed = True
    _INSTALLED = True
