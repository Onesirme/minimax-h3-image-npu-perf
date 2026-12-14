"""Persistent pre-faulted POSIX /dev/shm ring to eliminate per-image page faults on CPU 0."""
import atexit
import os
import threading
from multiprocessing import shared_memory
import numpy as np

_LOCK = threading.Lock()
_SLOTS = 12
_SLOT_BYTES = 64 * 1024 * 1024  # 64 MiB (> 48 MiB 4K RGB)
_SEND_RING = None
_SEND_IDX = 0
_RECV_CACHE = {}
_INSTALLED = False


def _cleanup_send():
    global _SEND_RING
    ring = _SEND_RING
    _SEND_RING = None
    if not ring:
        return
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
    for i in range(_SLOTS):
        name = f"h3_ring_{pid}_{i}"
        try:
            old = shared_memory.SharedMemory(name=name)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass
        shm = shared_memory.SharedMemory(name=name, create=True, size=_SLOT_BYTES)
        # Pre-fault every 4KB page once at startup so hot copies take ~8ms instead of ~400ms
        mv = np.ndarray((_SLOT_BYTES // 4096,), dtype=np.uint8, buffer=shm.buf, strides=(4096,))
        mv[:] = 0
        ring.append(shm)
    _SEND_RING = ring
    atexit.register(_cleanup_send)
    print(f"[H3] shm_ring initialized slots={_SLOTS} slot_mib={_SLOT_BYTES // (1024*1024)} pid={pid}", flush=True)
    return ring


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
        global _SEND_IDX
        if array.dtype.hasobject:
            return orig_to(array)
        arr = np.ascontiguousarray(array)
        nbytes = arr.nbytes
        if nbytes < 1024 * 1024 or nbytes > _SLOT_BYTES:
            return orig_to(arr)
        with _LOCK:
            ring = _ensure_send_ring()
            shm = ring[_SEND_IDX % _SLOTS]
            _SEND_IDX += 1
        dst = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf[:nbytes])
        np.copyto(dst, arr)
        return {
            "__h3_ring__": True,
            "name": shm.name,
            "shape": list(arr.shape),
            "numpy_dtype": str(arr.dtype),
            "nbytes": nbytes,
        }

    def _ring_array_from_shm(handle):
        if not handle.get("__h3_ring__"):
            return orig_from(handle)
        name = handle["name"]
        with _LOCK:
            shm = _RECV_CACHE.get(name)
            if shm is None:
                shm = shared_memory.SharedMemory(name=name)
                if not _RECV_CACHE:
                    atexit.register(_cleanup_recv)
                _RECV_CACHE[name] = shm
        return np.ndarray(
            handle["shape"],
            dtype=np.dtype(handle["numpy_dtype"]),
            buffer=shm.buf[: handle["nbytes"]],
        )

    def _ring_unlink(handle):
        if handle.get("__h3_ring__"):
            return
        if orig_unlink is not None:
            return orig_unlink(handle)

    _ipc._array_to_shm = _ring_array_to_shm
    _ipc._array_from_shm = _ring_array_from_shm
    if orig_unlink is not None:
        _ipc._unlink_shm_handle = _ring_unlink
    _ipc._h3_shm_ring_installed = True
    _INSTALLED = True
