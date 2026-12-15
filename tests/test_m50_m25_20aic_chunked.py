"""M25 chunk traversal, FP32 accuracy and independent request spans."""
import math
import os
from types import SimpleNamespace

import pytest
import torch

import catlass_fc1 as fc
import tp_overlap


ROWS = (600, 1792, 3072, 3328, 16504, 16528, 33056, 49584)
WIDTH = 5376


def same_bits(a, b):
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.no_grad()
def verify_projection(k, rows, cores, reference=None):
    """Pass a queued R53 launcher for paired checks with identical inputs."""
    lib = fc.load()
    assert lib is not None
    raw = torch.randn(WIDTH, k, device="npu", dtype=torch.bfloat16)
    x = torch.randn(rows, k, device="npu", dtype=torch.bfloat16)
    ref = x.float() @ raw.float().t()
    layer = SimpleNamespace(weight=raw, bias=None)
    assert fc.install_mm(layer)
    weight = layer.weight
    y = x.new_empty((rows, WIDTH))
    other = torch.empty_like(y)
    lib.launch_mm((x, weight, y), rows, k, cores, 0)
    lib.launch_mm((x, weight, other), rows, k, cores, 1)
    same_bits(y, other)
    if reference is not None:
        reference((x, weight, other), rows, k, cores)
        same_bits(y, other)
    elif cores == lib.cores():
        # Backwards-compatible queue call without the two optional arguments.
        lib.launch_mm((x, weight, other), rows, k)
        same_bits(y, other)
    assert torch.isfinite(y).all().item()
    mse = (ref - y.float()).square().mean().item()
    psnr = 10 * math.log10(ref.abs().amax().item() ** 2 / mse) if mse else math.inf
    assert psnr >= 65.0, (cores, k, rows, psnr)
    del ref
    spans, _, _ = tp_overlap.peer_hbm_plan(rows, is_fc2=k == 7168, full_aiv=2 * cores)

    def chunked():
        for sl in spans:
            layer._h3_m25_mm(x[sl], other[sl])

    chunked()
    same_bits(y, other)
    if rows in (33056, 49584):
        for start in range(0, rows, 16528):
            end = start + 16528
            x[start:end].neg_()
            chunked()
            assert other[start:end].ne(y[start:end]).any().item()
            if start:
                same_bits(y[:start], other[:start])
            if end < rows:
                same_bits(y[end:], other[end:])
            x[start:end].neg_()
    return psnr


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires prebuilt NPU kernels")
@pytest.mark.parametrize("k", (3584, 7168))
@pytest.mark.parametrize("rows", ROWS)
def test_chunked_projection(monkeypatch, rows, k):
    import torch_npu

    monkeypatch.setenv(fc.FLAG, "1")
    torch_npu.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(50)
    cores = min(fc.load().cores(), torch.npu.get_device_limit(0)["cube_core_num"])
    verify_projection(k, rows, cores)


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires NPU tensors")
def test_clamp_and_short_chunk_reset(monkeypatch):
    import torch_npu

    torch_npu.npu.set_device(0)
    calls = []
    queue = SimpleNamespace(cores=lambda: 24, launch_mm=lambda *args: calls.append(args[3:]))
    monkeypatch.setattr(fc, "load", lambda: queue)
    monkeypatch.setattr(torch.npu, "get_device_limit", lambda dev: {"cube_core_num": 20})
    layer = SimpleNamespace(weight=torch.empty(WIDTH, 3584, device="npu", dtype=torch.bfloat16))
    assert fc.install_mm(layer)
    x = layer.weight.new_empty((1792, 3584))
    y = x.new_empty((1792, WIDTH))
    for rows in (1792, 1024, 1792, 600, 1792, 1792):
        layer._h3_m25_mm(x[:rows], y[:rows])
    assert calls == [(20, f) for f in (0, 1, 0, 0, 0, 1)]
