"""R56f quota, PNG builder and RGB ownership regressions."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

import direct_png as png
import fast_json


@pytest.mark.parametrize("root,parent,leaf,v1,affinity,expected", [
    ("max", 1, "max", -1, 24, 1),
    (20, 16, 8, -1, 24, 8),
    (4, 16, 8, -1, 24, 4),
    (20, 16, 8, 2, 24, 2),
    (20, 16, 8, 6, 3, 3),
])
def test_all_cpu_limits(monkeypatch, root, parent, leaf, v1, affinity, expected):
    base = Path("/sys/fs/cgroup")
    files = {Path("/proc/self/cgroup"): "0::/pod/group/worker\n",
             base / "cpu/cpu.cfs_quota_us": str(v1 * 100000),
             base / "cpu/cpu.cfs_period_us": "100000"}
    for name, quota in (("", root), ("pod", parent), ("pod/group/worker", leaf)):
        value = "max" if quota == "max" else str(quota * 100000)
        files[base / name / "cpu.max"] = value + " 100000"

    def read(path):
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(affinity))
    assert fast_json._effective_cpus() == expected


@pytest.mark.parametrize("rel", ["pod/../outside", "/outside"])
def test_unsafe_cgroup_path(monkeypatch, rel):
    def read(path):
        if path == Path("/proc/self/cgroup"):
            return "0::/" + rel
        if path.name == "cpu.max":
            assert path == Path("/sys/fs/cgroup/cpu.max")
            return "200000 100000"
        raise FileNotFoundError(path)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(24))
    monkeypatch.setattr(Path, "read_text", read)
    assert fast_json._effective_cpus() == 2


def test_gcc_lock_and_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("H3_PNG_CACHE", str(tmp_path))

    def compiler(cmd, **kwargs):
        assert cmd[0] == "gcc" and kwargs["timeout"] == 60
        lock, = tmp_path.glob("*/*.lock")
        with lock.open("a") as waiter, pytest.raises(BlockingIOError):
            fcntl.flock(waiter, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise subprocess.TimeoutExpired(cmd, 60)

    run = Mock(side_effect=compiler)
    monkeypatch.setattr(subprocess, "run", run)
    assert png._library.__wrapped__() is None
    run.assert_called_once()
    assert not list(tmp_path.rglob("*.so"))


def test_busy_lock_expires(monkeypatch, tmp_path):
    monkeypatch.setenv("H3_PNG_CACHE", str(tmp_path))
    monkeypatch.setattr(png, "monotonic", Mock(side_effect=[0, 61]))
    monkeypatch.setattr(fcntl, "flock", Mock(side_effect=BlockingIOError))
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    assert png._library.__wrapped__() is None
    run.assert_not_called()


def test_rgb_restore_and_failure(monkeypatch):
    rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    before = png._owned_rgb.copy()
    restore, args = png._share(rgb)
    path = "/dev/shm/h3_rgb_" + args[0]
    assert png._owned_rgb == before | {path}
    assert np.array_equal(restore(*args).pixels, rgb)
    assert png._owned_rgb == before and not Path(path).exists()
    monkeypatch.setattr(os, "posix_fallocate", Mock(side_effect=OSError("full")))
    with pytest.raises(OSError, match="full"):
        png._share(rgb)
    assert png._owned_rgb == before


def test_abandoned_rgb_at_exit():
    code = """
import direct_png as png
from pathlib import Path
png._share(png.np.zeros((2, 2, 3), dtype=png.np.uint8))
path, = png._owned_rgb
assert Path(path).exists()
print(path)
"""
    path = Path(subprocess.check_output([sys.executable, "-c", code], text=True).strip())
    assert path.parent == Path("/dev/shm") and path.name.startswith("h3_rgb_")
    assert not path.exists()


def test_m9_launch_and_swizzle():
    src = Path(png.__file__).with_name("m9_fc1.cpp").read_text()
    assert "m9mm_ex(stream, x, w, y, m, k, cores, 0)" in src
    for name in ("m9_fc1_tail", "m9mm_ex", "m9_strassen_bpre", "m9_strassen_apre",
                 "m9_strassen_fc1", "m9_strassen_fc1_apre"):
        body = src.split(f'int {name}(', 1)[1].split("\n}", 1)[0]
        limit = "m9aiv" if name in ("m9_strassen_bpre", "m9_strassen_apre") else "m9cores"
        assert f"cores = launch_cores(cores, {limit}());" in body
        assert "<<<cores," in body
        if name.startswith("m9_strassen_fc1"):
            small, large = body.split("if (cores <= 20)", 1)[1].split("else", 1)
            assert "strassen_fc1_swiglu_spans<2, 6" in small
            assert "strassen_fc1_swiglu_spans<2, 5" in large


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires locked NPU and prebuilt M9")
@pytest.mark.parametrize("cores", [20, 24])
def test_m9_device_limit(cores):
    # Device limits can only be set once per process.
    code = """
import sys
import torch
import torch_npu
import catlass_fc1 as fc
cores = int(sys.argv[1])
torch.npu.set_device(0)
torch.npu.set_device_limit(0, cores, 2 * cores)
lib = fc.load()
assert (lib.cores(), lib.aiv()) == (cores, 2 * cores)
x = torch.ones((128, 5376), dtype=torch.bfloat16, device="npu")
w = x.new_ones((14336, 5376))
y = x.new_empty((128, 7168))
tile = x.new_empty((24, 2, 128, 256))
for requested in (0, 20, 24):
    tile.zero_()
    lib.fc1_tail((x, w, y, tile), len(x), requested)
    used = min(requested or cores, cores)
    assert tile[:used].ne(0).any(dim=-1).any(dim=-1).any(dim=-1).all().item()
    if used < len(tile):
        assert not tile[used:].ne(0).any().item()
"""
    env = dict(os.environ, H3_CATLASS_FC1_SWIGLU="1")
    subprocess.run([sys.executable, "-c", code, str(cores)], env=env, check=True)
