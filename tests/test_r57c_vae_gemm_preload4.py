"""R57c paired PingpongBias/Preload GEMMs with an isolated quota per process."""
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import vae_ascendc as ext


def inputs(name, batch, seq):
    def rand(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    k = 4096 if name == "w2" else 1024
    n = {"w1": 8192, "qkv": 3072}.get(name, 1024)
    w = rand(k // 16, n // 16, 16, 16).mul_(k ** -0.5)
    b = rand(n).mul_(0.02).float()
    x = rand(batch, seq, 1024)
    if name == "qkv":
        return x, w, b, rand(1, seq, 1, 32), rand(1, seq, 1, 32)
    if name == "w1":
        return x, w, b
    a = rand(batch, 16, seq, 64) if name == "out" else rand(batch, seq, k)
    return a, w, b, x, rand(1024)


# R57c paired minimum over both ranks. Each entry is (BF16, FP32).
SCHEDULES = {
    20: {"qkv": (45, 20), "out": (43, 19), "w1": (40, 17), "w2": (45, 21)},
    24: {"qkv": (45, 21), "out": (44, 20), "w1": (40, 16), "w2": (44, 20)},
}


def check_bits(reference, actual):
    for ref, got in zip(reference, actual, strict=True):
        assert ref.shape == got.shape and ref.dtype == got.dtype == torch.bfloat16
        assert torch.equal(ref.cpu().view(torch.int16), got.cpu().view(torch.int16))


def check(reference, actual, dtype):
    errors = max_ulp = 0
    aa = bb = ab = noise = peak = 0.0
    count = 0
    for ref, got in zip(reference, actual, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == torch.bfloat16
        for a, b in zip(ref.cpu().flatten().split(1 << 20), got.cpu().flatten().split(1 << 20)):
            i, j = a.view(torch.int16).int(), b.view(torch.int16).int()
            errors += int((i != j).sum())
            i = torch.where(i < 0, -32768 - i, i)
            j = torch.where(j < 0, -32768 - j, j)
            max_ulp = max(max_ulp, int((i - j).abs().max()))
            a, b = a.double(), b.double()
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            aa += float(a.dot(a))
            bb += float(b.dot(b))
            ab += float(a.dot(b))
            noise += float((a - b).square().sum())
            peak = max(peak, float(a.abs().max()))
            count += a.numel()
    psnr = 10 * math.log10(peak * peak * count / noise) if noise else math.inf
    cos = ab / math.sqrt(aa * bb)
    print(f"{errors=} {max_ulp=} {psnr=} {cos=} NaN=0 Inf=0", flush=True)
    threshold = 60.0 if dtype == torch.bfloat16 else 100.0
    min_cos = 0.9999 if dtype == torch.bfloat16 else 0.99999
    assert psnr >= threshold and cos >= min_cos, (psnr, cos, max_ulp)


@pytest.mark.parametrize("quota", [0, 18, 20, 24])
def test_workspace_reuse(monkeypatch, quota):
    import ascendc_runtime as runtime

    lib = Mock()
    lib.aic.return_value = 24
    lib.aiv.return_value = 48
    npu = Mock()
    npu.current_device.return_value = 0
    npu.get_device_limit.return_value = dict(cube_core_num=quota, vector_core_num=2 * quota)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", Mock())
    monkeypatch.setattr(ext, "load", lambda: lib)
    monkeypatch.setattr(runtime, "_limit_cache", {})
    monkeypatch.setattr(runtime, "_limit_getter", None)
    ops = ext.current_ops()
    # A zero device limit means no quota. Zero physical cores disable the ops.
    assert ops.cubes == (quota or 24)
    assert ops.tuned == (ops.cubes in (20, 24))
    x = torch.empty(1, 261, 1024, dtype=torch.bfloat16)
    q = torch.empty(1, 16, 261, 64, dtype=x.dtype)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        ops._workspace(x, dtype)
    saved = dict(ops._ws)
    for _ in range(3):
        ops.w1_swiglu(x, x, x, variant=40)
        ops.qkv_pack(x, x, x, x, x, variant=16)
        ops.proj_scale(q, x, x, x, x, variant=40)
        ops.fa261(q, q, q)
        for key, buf in saved.items():
            assert ops._ws[key] is buf
        for launch, dtype in ((lib.queued_w1, torch.bfloat16), (lib.queued_qkv, torch.float32),
                              (lib.queued_proj_scale, torch.bfloat16), (lib.queued_fa261, torch.float16)):
            assert launch.call_args.args[1][-1].data_ptr() == saved[x.device, dtype].data_ptr()
    npu.get_device_limit.assert_called_once_with(0)
    lib.aic.return_value = 0
    assert ext.current_ops() is None


@torch.inference_mode()
def exercise(cubes):
    import torch_npu

    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, cubes, cubes * 2)
    torch.manual_seed(57)
    torch.npu.reset_peak_memory_stats()
    ops = ext.current_ops()
    assert (ops.cubes, ops.cores) == (cubes, 2 * cubes)
    for batch, seq in ((1, 523), (221, 261)):
        for name, fn, legacy in (("w1", ops.w1_swiglu, 4), ("qkv", ops.qkv_pack, 3),
                                 ("w2", ops.proj_scale, int(cubes == 20)), ("out", ops.proj_scale, 2)):
            args = inputs(name, batch, seq)

            def call(variant):
                value = fn(*args, variant=variant)
                return value if isinstance(value, tuple) else (value,)

            ref = call(8 + legacy)
            for variant, dtype in zip(SCHEDULES[cubes][name], (torch.bfloat16, torch.float32)):
                print(cubes, batch * seq, name, dtype, variant, flush=True)
                first = call(variant)
                key = (args[0].device, dtype)
                buf = ops._ws[key]
                assert buf.numel() == cubes * 4 * 128 * 256
                check_bits(first, call(variant))
                args[0].neg_()
                call(variant)
                args[0].neg_()
                buf.fill_(float("nan"))
                again = call(variant)
                assert ops._ws[key] is buf
                check_bits(first, again)
                print("repeat_bits=0 isolation_bits=0", flush=True)
                check(ref, first, dtype)
                del first, again
            del ref, args


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires a prebuilt extension and NPU lock")
@pytest.mark.parametrize("cubes", [20, 24])
def test_preload4(cubes):
    subprocess.run([sys.executable, __file__, str(cubes)], check=True)


if __name__ == "__main__":
    try:
        exercise(int(sys.argv[1]))
    finally:
        print("HBM_bytes", torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved(), flush=True)
