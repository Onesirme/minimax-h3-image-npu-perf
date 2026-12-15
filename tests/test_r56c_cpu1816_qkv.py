"""CPU scheduling and 4K QKV bitwise comparisons against isolated requests."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import launch
from plugin import fast_json
from plugin import catlass_qkv as qkv


@pytest.mark.parametrize("quota", [False, True], ids=["affinity", "cgroup-v2"])
@pytest.mark.parametrize("cpus, builds, workers, pace_ms", [
    (1, 1, 1, 400), (2, 2, 1, 400), (3, 3, 2, 0),
    (4, 4, 2, 0), (8, 5, 3, 0), (16, 5, 3, 0),
])
def test_cpu_limits(monkeypatch, quota, cpus, builds, workers, pace_ms):
    def read(path):
        if quota and str(path) == "/sys/fs/cgroup/cpu.max":
            return f"{cpus * 100000} 100000"
        raise FileNotFoundError

    for key in ("H3_BUILD_WORKERS", "H3_POSTPROC_WORKERS", "H3_POSTPROC_PACE_MS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("H3_WAVE", "3")
    monkeypatch.setenv("H3_ASYNC_POSTPROC", "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(32 if quota else cpus))
    monkeypatch.setattr(Path, "read_text", read)
    assert fast_json._effective_cpus() == cpus
    assert launch._build_workers(range(5)) == builds
    assert fast_json._workers() == workers
    server = SimpleNamespace(_build_image_generation_response=lambda request: None)
    fast_json.install(server)
    request = SimpleNamespace(response_format="b64_json", output_format="png")
    response = server._build_image_generation_response(request=request)
    with response.pool:
        assert response.pace_s * 1000 == pace_ms


def test_build_override_and_fallback(monkeypatch):
    monkeypatch.setattr(fast_json, "_effective_cpus", lambda: 1)
    for value, expected in (("3", 3), ("0", 1), ("7", 5)):
        monkeypatch.setenv("H3_BUILD_WORKERS", value)
        assert launch._build_workers(range(5)) == expected
    monkeypatch.delenv("H3_BUILD_WORKERS")
    monkeypatch.delattr(fast_json, "_effective_cpus")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(2))
    assert launch._build_workers(range(5)) == 2
    monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert launch._build_workers(range(5)) == 4


def test_four_slot_workspace():
    module = SimpleNamespace(pack=lambda tensors, *args: tensors[8], cores=lambda: 24)
    pack = qkv._preload_pack(module)
    tile = torch.empty((24, 2, 128, 256), device="meta", dtype=torch.bfloat16)
    tensors = (None,) * 8 + (tile, None, None)
    for cores in (20, 24, 0):
        args = (tensors, None, 1e-6, 2, 25344, cores, 2, 3)
        scratch = pack(*args, 1)
        assert scratch.shape == (cores or 24, 4, 128, 256)
        assert pack(*args, 1) is scratch
        assert pack(*args, 3) is tile


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires locked NPU and built QKV")
@pytest.mark.parametrize("cores", (20, 24))
def test_preload4(cores, tmp_path):
    # Separate processes prevent the loader reusing the same r24_ops.so.
    env = dict(os.environ, H3_CATLASS_QKV_PACK="1")
    for phase in ("solo", "packed"):
        subprocess.run([sys.executable, __file__, str(cores), phase, str(tmp_path)],
                       check=True, env=env)


@torch.inference_mode()
def _verify(cores, phase, directory):
    import torch_npu

    npu = torch_npu.npu
    npu.set_device(0)
    npu.set_device_limit(0, cube_num=cores, vector_num=2 * cores)
    assert npu.get_device_limit(0) == dict(cube_core_num=cores, vector_core_num=2 * cores)
    reference = os.getenv("R56C_R53")
    if phase == "solo" and reference:
        spec = importlib.util.spec_from_file_location("_r24", reference)
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
    else:
        lib = qkv.load()
    assert lib is not None
    torch.manual_seed(5601)
    npu.manual_seed(5601)
    total, used, pad, half, cap = 16528, 16504, 16640, 8264, 25344

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    w = qkv.pack_strassen(rand(10752, 5376).mul_(5376 ** -0.5))
    qw, kw = rand(128), rand(128)
    x, rope = rand(3 * total, 5376), rand(3 * total, 96)
    wa, wb = x.new_empty((4, cap, 2688)), torch.empty_like(w)
    tile = x.new_empty((cores, 2, 128, 256))
    lib.strassen_bpre((w, wb), cores * 2)

    def run(start, batch):
        rows = slice(start * total, (start + batch) * total)
        for i in range(batch):
            lib.strassen_apre((x[rows], wa), cap, i * total, i * half, half,
                              cores * 2, 0, half, total)
        meta = tuple([min(i, batch) * pad for i in (1, 2, 3)] +
                     [total] * batch + [0] * (3 - batch) + [used] * batch + [0] * (3 - batch))
        out = tuple(x.new_full((batch, 28, pad, 128), float("nan"), dtype=dtype)
                    for dtype in (torch.bfloat16, torch.bfloat16, torch.float16))
        lib.pack((x[rows], w, qw, kw, rope[rows], *out, tile, wa, wb),
                 meta, 1e-6, 2, cap, cores, *qkv._schedule(cores, batch), 1)
        assert all(torch.isfinite(t).all().item() for t in out)
        return out

    if phase == "solo":
        for i in range(3):
            bits = tuple(t[0].view(torch.int16).cpu() for t in run(i, 1))
            torch.save(bits, directory / f"{i}.pt")
        return

    for batch in (3, 2, 1):
        outputs = run(0, batch)
        for i in range(batch):
            solo = torch.load(directory / f"{i}.pt", weights_only=True, mmap=True)
            for label, actual, expected in zip("QKV", outputs, solo):
                assert torch.equal(actual[i].view(torch.int16).cpu(), expected), (cores, batch, i, label)
        print(cores, batch, "isolation_diff_bits=0", "R53_diff_bits=0" if reference else "")


if __name__ == "__main__":
    _verify(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
