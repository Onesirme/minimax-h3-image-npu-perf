"""Tests for bounded sliding-window NFS safetensors prefetcher."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import nfs_prefetch as npf


def _fake_weight_utils(fs_type="nfs", total_bytes=60 << 30, avail_bytes=50 << 30):
    return NS(
        _natural_sort_key=lambda p: p,
        _get_fs_type=lambda files: fs_type,
        _get_checkpoints_size_bytes=lambda files: total_bytes,
        _get_available_ram_bytes=lambda: avail_bytes,
        enable_tqdm=lambda flag: False,
        should_skip_weight=lambda name, ids: False,
        DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS=4,
        DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE=8 << 20,
    )


def test_passthrough_on_local_xfs_or_fits_in_ram():
    calls = []

    def native(files, use_tqdm, strategy=None, ids=None, **kw):
        calls.append((list(files), strategy))
        yield "w", torch.zeros(1)

    for fs_type, total, avail in (("xfs", 60 << 30, 32 << 30), ("nfs", 16 << 30, 50 << 30)):
        wu = _fake_weight_utils(fs_type=fs_type, total_bytes=total, avail_bytes=avail)
        wrapped = npf.wrap_safetensors_iterator(native, wu)
        with patch.dict(os.environ, {"H3_NFS_PREFETCH": "1"}):
            out = list(wrapped(["a.safetensors", "b.safetensors"], False))
        assert len(out) == 1
    assert len(calls) == 2


def test_sliding_window_streams_and_evicts_exact_tensors(tmp_path):
    from safetensors.torch import save_file

    files = []
    expected = {}
    for i in range(4):
        p = tmp_path / f"shard_{i:02d}.safetensors"
        t = torch.arange(16, dtype=torch.float32) + i * 100
        save_file({f"layer.{i}.w": t}, str(p))
        files.append(str(p))
        expected[f"layer.{i}.w"] = t

    streamed, evicted = [], []
    orig_stream = npf._stream_file
    orig_evict = npf._evict_file

    def spy_stream(path, num_threads=4, chunk_bytes=4 << 20):
        streamed.append(Path(path).name)
        return orig_stream(path, num_threads=num_threads, chunk_bytes=chunk_bytes)

    def spy_evict(path):
        evicted.append(Path(path).name)
        return orig_evict(path)

    wu = _fake_weight_utils(fs_type="nfs", total_bytes=62 << 30, avail_bytes=52 << 30)
    wrapped = npf.wrap_safetensors_iterator(lambda *a, **k: iter(()), wu)

    with patch.dict(os.environ, {"H3_NFS_PREFETCH": "1", "H3_NFS_WINDOW": "2"}), \
            patch.object(npf, "_dist_rank_world", return_value=(0, 1)), \
            patch.object(npf, "_stream_file", side_effect=spy_stream), \
            patch.object(npf, "_evict_file", side_effect=spy_evict):
        got = dict(wrapped(files, False))

    assert set(got.keys()) == set(expected.keys())
    for k, v in expected.items():
        assert torch.equal(got[k], v)
    assert sorted(streamed) == [f"shard_{i:02d}.safetensors" for i in range(4)]
    assert sorted(evicted) == [f"shard_{i:02d}.safetensors" for i in range(4)]


def test_two_rank_coordinated_prefetch_no_premature_evict(tmp_path):
    from safetensors.torch import save_file

    files = []
    expected = {}
    for i in range(4):
        p = tmp_path / f"r2_shard_{i:02d}.safetensors"
        t = torch.arange(8, dtype=torch.float32) + i * 10
        save_file({f"b.{i}.w": t}, str(p))
        files.append(str(p))
        expected[f"b.{i}.w"] = t

    streamed_lock = threading.Lock()
    streamed = []
    orig_stream = npf._stream_file
    tls = threading.local()

    def tl_rank():
        return getattr(tls, "rw", (0, 2))

    def spy_stream(path, num_threads=4, chunk_bytes=4 << 20):
        with streamed_lock:
            streamed.append(Path(path).name)
        return orig_stream(path, num_threads=num_threads, chunk_bytes=chunk_bytes)

    wu = _fake_weight_utils(fs_type="nfs", total_bytes=62 << 30, avail_bytes=52 << 30)
    wrapped = npf.wrap_safetensors_iterator(lambda *a, **k: iter(()), wu)

    def worker(r):
        tls.rw = (r, 2)
        out = {}
        for k, v in wrapped(files, False):
            if r == 1:
                time.sleep(0.03)  # Rank 1 intentionally lags behind Rank 0
            out[k] = v
        return out

    with patch.dict(os.environ, {"H3_NFS_PREFETCH": "1", "H3_NFS_WINDOW": "2"}), \
            patch.object(npf, "_dist_rank_world", side_effect=tl_rank), \
            patch.object(npf, "_stream_file", side_effect=spy_stream):
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(worker, 0)
            f1 = ex.submit(worker, 1)
            out0, out1 = f0.result(timeout=15), f1.result(timeout=15)

    for out in (out0, out1):
        assert set(out.keys()) == set(expected.keys())
        for k, v in expected.items():
            assert torch.equal(out[k], v)
    # Every shard streamed ONCE across the 2 ranks (zero duplicate NFS reads!)
    assert sorted(streamed) == [f"r2_shard_{i:02d}.safetensors" for i in range(4)]
