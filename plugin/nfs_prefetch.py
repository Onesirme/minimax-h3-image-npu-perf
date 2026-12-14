"""Bounded sliding-window sequential NFS prefetcher for low-RAM multi-shard checkpoints.

When vLLM detects NFS checkpoints whose total size exceeds 90% of available RAM,
upstream disables auto-prefetch and falls back to un-prefetched mmap random page
faults across both TP ranks simultaneously (~30 MB/s on high-latency NFS).
This module replaces that fallback with a bounded 1-2 shard lookahead using
multi-stream sequential pread() into the shared OS page cache (each shard read
once across TP ranks) plus POSIX_FADV_DONTNEED eviction of consumed shards.
"""
import atexit
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch
import torch.distributed as dist

_NET_FS = ("nfs", "nfs4", "lustre")


def _fadvise(fd, flag_name):
    advise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, flag_name, None)
    if advise is not None and flag is not None:
        try:
            advise(fd, 0, 0, flag)
        except OSError:
            pass


def _stream_file(path, num_threads=4, chunk_bytes=4 << 20):
    """Stream one shard sequentially into OS page cache using concurrent pread spans."""
    size = os.path.getsize(path)
    if size <= 0:
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        _fadvise(fd, "POSIX_FADV_SEQUENTIAL")
        n = max(1, min(num_threads, (size + chunk_bytes - 1) // chunk_bytes))
        span = ((size + n - 1) // n + chunk_bytes - 1) // chunk_bytes * chunk_bytes

        def read_span(start, end):
            pos = start
            while pos < end:
                buf = os.pread(fd, min(chunk_bytes, end - pos), pos)
                if not buf:
                    break
                pos += len(buf)

        if n == 1:
            read_span(0, size)
        else:
            with ThreadPoolExecutor(max_workers=n, thread_name_prefix="h3-nfs-io") as io_pool:
                futs = []
                for start in range(0, size, span):
                    futs.append(io_pool.submit(read_span, start, min(size, start + span)))
                for f in futs:
                    f.result()
    finally:
        os.close(fd)


def _evict_file(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        _fadvise(fd, "POSIX_FADV_DONTNEED")
    finally:
        os.close(fd)


def _touch_atomic(marker: Path):
    tmp = marker.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_bytes(b"1")
    os.replace(tmp, marker)


def _wait_marker(marker: Path, timeout_s: float = 180.0):
    deadline = time.monotonic() + timeout_s
    while not marker.exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def _dist_rank_world():
    if dist.is_available() and dist.is_initialized():
        try:
            return dist.get_rank(), dist.get_world_size()
        except Exception:
            pass
    return 0, 1


def _should_use_sliding_window(weight_utils, sorted_files, safetensors_load_strategy):
    mode = os.getenv("H3_NFS_PREFETCH", "1")
    if mode == "0" or safetensors_load_strategy is not None or len(sorted_files) < 2:
        return False, 0
    avail_bytes = weight_utils._get_available_ram_bytes()
    if mode == "force":
        return True, avail_bytes
    fs_type = (weight_utils._get_fs_type(sorted_files) or "").lower()
    if fs_type not in _NET_FS:
        return False, avail_bytes
    total_bytes = weight_utils._get_checkpoints_size_bytes(sorted_files)
    fits_in_ram = total_bytes <= 0.90 * avail_bytes
    # Upstream already prefetches when the full checkpoint fits in 90% of RAM.
    return (not fits_in_ram), avail_bytes


def wrap_safetensors_iterator(native, weight_utils):
    """Wrap vLLM's safetensors_weights_iterator with bounded NFS sliding-window prefetch."""
    if getattr(native, "_h3_nfs_wrapped", False):
        return native

    def wrapped(
        hf_weights_files,
        use_tqdm_on_load,
        safetensors_load_strategy=None,
        local_expert_ids=None,
        *,
        safetensors_prefetch_num_threads=getattr(weight_utils, "DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS", 4),
        safetensors_prefetch_block_size=getattr(weight_utils, "DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE", 8 << 20),
    ):
        sorted_files = sorted(hf_weights_files, key=weight_utils._natural_sort_key)
        active, avail_bytes = _should_use_sliding_window(weight_utils, sorted_files, safetensors_load_strategy)
        if not active:
            yield from native(
                hf_weights_files,
                use_tqdm_on_load,
                safetensors_load_strategy,
                local_expert_ids,
                safetensors_prefetch_num_threads=safetensors_prefetch_num_threads,
                safetensors_prefetch_block_size=safetensors_prefetch_block_size,
            )
            return

        from safetensors import safe_open
        from tqdm.auto import tqdm

        rank, world_size = _dist_rank_world()
        window = int(os.getenv("H3_NFS_WINDOW", "2" if avail_bytes >= (24 << 30) else "1"))
        window = max(1, min(window, 3))
        threads = max(1, min(int(os.getenv("H3_NFS_THREADS", "4")), 8))
        tag = hashlib.sha256("|".join(sorted_files).encode("utf-8")).hexdigest()[:12]
        tmp_dir = Path(tempfile.gettempdir()) / f"h3_nfs_pf_{os.getppid()}_{tag}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            atexit.register(shutil.rmtree, tmp_dir, True)
            print(
                f"[H3] NFS sliding-window prefetch active: shards={len(sorted_files)} "
                f"window={window} threads={threads} world={world_size} avail={avail_bytes / 2**30:.2f}GiB",
                flush=True,
            )

        futs = {}
        evicted = set()
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"h3-nfs-r{rank}")

        def submit_owned(i):
            if i < len(sorted_files) and (i % world_size) == rank and i not in futs:
                path = sorted_files[i]
                marker = tmp_dir / f"ready_{i}"

                def _job():
                    try:
                        _stream_file(path, num_threads=threads)
                    except OSError:
                        pass
                    finally:
                        _touch_atomic(marker)

                futs[i] = pool.submit(_job)

        def all_ranks_done(i):
            return all((tmp_dir / f"done_{i}_r{r}").exists() for r in range(world_size))

        try:
            # Prime initial sliding window across ranks (Rank 0 -> shard 0, Rank 1 -> shard 1, ...).
            for k in range(min(len(sorted_files), max(world_size, window))):
                submit_owned(k)

            bar = tqdm(
                enumerate(sorted_files),
                total=len(sorted_files),
                desc="Loading safetensors checkpoint shards (H3 NFS prefetch)",
                disable=not weight_utils.enable_tqdm(use_tqdm_on_load),
                bar_format=getattr(weight_utils, "_BAR_FORMAT", None),
            )
            should_skip = getattr(weight_utils, "should_skip_weight", lambda _n, _e: False)
            for idx, st_file in bar:
                for look in range(idx, min(len(sorted_files), idx + window + 1)):
                    submit_owned(look)
                if idx in futs:
                    futs[idx].result()
                elif world_size > 1:
                    _wait_marker(tmp_dir / f"ready_{idx}", timeout_s=180.0)

                with safe_open(st_file, framework="pt") as f:
                    for name in f.keys():  # noqa: SIM118
                        if not should_skip(name, local_expert_ids):
                            yield name, f.get_tensor(name)

                _touch_atomic(tmp_dir / f"done_{idx}_r{rank}")
                if rank == 0:
                    for evict_idx in range(0, max(0, idx - 1)):
                        if evict_idx not in evicted and all_ranks_done(evict_idx):
                            _evict_file(sorted_files[evict_idx])
                            evicted.add(evict_idx)
        finally:
            pool.shutdown(wait=True)
            if rank == 0:
                # Only evict shards already consumed by all ranks; never evict under a trailing peer.
                for i in range(len(sorted_files)):
                    if i not in evicted and all_ranks_done(i):
                        _evict_file(sorted_files[i])
                        evicted.add(i)
                if all(all_ranks_done(i) for i in range(len(sorted_files))):
                    shutil.rmtree(tmp_dir, ignore_errors=True)

    wrapped._h3_nfs_wrapped = True
    return wrapped


def install_nfs_prefetch():
    """Patch vLLM and vLLM-Omni safetensors iterators before checkpoint loading."""
    if os.getenv("H3_NFS_PREFETCH", "1") == "0":
        return False
    try:
        from vllm.model_executor.model_loader import weight_utils
    except ImportError:
        return False
    wrapped = wrap_safetensors_iterator(weight_utils.safetensors_weights_iterator, weight_utils)
    weight_utils.safetensors_weights_iterator = wrapped
    try:
        from vllm_omni.diffusion.model_loader import diffusers_loader
        diffusers_loader.safetensors_weights_iterator = wrapped
    except ImportError:
        pass
    return True
