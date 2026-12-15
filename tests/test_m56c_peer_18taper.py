import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import tp_overlap as tp


@pytest.fixture(autouse=True)
def clear_peer_env(monkeypatch):
    for op in ("OUT", "FC2"):
        monkeypatch.delenv(f"H3_PEER_TAPER_{op}", raising=False)
        for batch in (1, 2, 3):
            monkeypatch.delenv(f"H3_PEER_CHUNKS_B{batch}_{op}", raising=False)
        for key in ("AIV", "TAPER"):
            monkeypatch.delenv(f"H3_PEER_{op}_{key}", raising=False)


@pytest.mark.parametrize("quota", [40, 48])
def test_peer_defaults(quota):
    plans = {
        16528: ((8, 16, True), (6, 8, False)),
        33056: ((16, 16, True), (18, 8, True)) if quota == 40 else ((14, 20, False), (10, 8, False)),
        49584: ((16, 16, False), (20, 8, True) if quota == 40 else (10, 10, True)),
    }
    for rows, pair in plans.items():
        for fc2, (chunks, mid, taper) in enumerate(pair):
            weights = (10, 18, 24, 24, 16, 8) if rows == 49584 and fc2 and quota == 40 else (10, 18, 24, 22, 16, 10)
            slices = tp.peer_hbm_slices(rows, chunks, taper, weights=weights)
            assert tp.peer_hbm_plan(rows, bool(fc2), quota) == (slices, mid, quota)


@pytest.mark.parametrize("quota", [40, 48])
@pytest.mark.parametrize("rows", [33056, 49584])
def test_tapered_peer_bits(monkeypatch, quota, rows):
    batch = rows // 16528
    monkeypatch.setenv(f"H3_PEER_CHUNKS_B{batch}_FC2", "18")
    monkeypatch.setenv("H3_PEER_FC2_TAPER", "1")
    slices, mid, tail = tp.peer_hbm_plan(rows, True, quota)
    assert len(slices) == 18 and (mid, tail) == (10 if batch == 3 and quota == 48 else 8, quota)
    assert all(s.start % 256 == 0 and s.stop > s.start for s in slices)
    assert slices[0].start == 0 and slices[-1].stop == rows
    assert all(a.stop == b.start for a, b in zip(slices, slices[1:]))
    gen = torch.Generator().manual_seed(56)
    a, b = torch.randn((2, rows, 16), generator=gen, dtype=torch.bfloat16)
    ref = (a.float() + b.float()).bfloat16()
    actual = torch.cat([(a[s].float() + b[s].float()).bfloat16() for s in slices])
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("op", ["OUT", "FC2"])
def test_notify_bounds_and_overrides(monkeypatch, op):
    monkeypatch.setenv(f"H3_PEER_CHUNKS_B2_{op}", "99")
    monkeypatch.setenv(f"H3_PEER_{op}_TAPER", "1")
    monkeypatch.setenv(f"H3_PEER_{op}_AIV", "60")
    slices, mid, tail = tp.peer_hbm_plan(33056, op == "FC2", 40)
    assert len(slices) == tp._PEER_MAX_CHUNKS == 20
    assert (mid, tail) == (40, 40)
    monkeypatch.setenv(f"H3_PEER_CHUNKS_B2_{op}", "8")
    monkeypatch.setenv(f"H3_PEER_{op}_TAPER", "0")
    monkeypatch.setenv(f"H3_PEER_{op}_AIV", "12")
    assert tp.peer_hbm_plan(33056, op == "FC2", 40) == (tp.peer_hbm_slices(33056, 8), 12, 40)
    monkeypatch.setenv(f"H3_PEER_TAPER_{op}", "1")
    assert tp.peer_hbm_plan(33056, op == "FC2", 40)[0] == tp.peer_hbm_slices(33056, 8, True)


def test_tp2_peer_bits():
    _run_tp2_peer_bits(batch=2)


def _run_tp2_peer_bits(batch):
    if os.getenv("H3_TEST_4K") != "1":
        import unittest
        raise unittest.SkipTest("requires both devices and prebuilt extensions")
    for cores in (20, 24):
        subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node=2", __file__, str(cores), str(batch)], check=True,
            env={**os.environ, "H3_CATLASS_FC1_SWIGLU": "1", "H3_CATLASS_OUT_FC2": "1"},
        )


def _check_rank(cores, batch=2):
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    import catlass_fc1

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.npu.set_device_limit(rank, cores, 2 * cores)
    torch.set_grad_enabled(False)
    torch.manual_seed(56 + rank)
    dist.init_process_group("gloo")
    rows = 16528 * batch
    ctx = tp.PeerHBMContext.try_create(dist.group.WORLD, max_rows=rows)
    assert ctx is not None and ctx.full_aiv == 2 * cores
    assert len(ctx.evs) == ctx.lib.PEER_MAX_CHUNKS == 20
    assert all(len(group) == 20 for group in ctx.my_ready + ctx.peer_ready)
    side = torch.npu.Stream()

    def bf(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16).mul_(0.125)

    table = bf(batch, 5376)
    idx = torch.arange(rows, device="npu", dtype=torch.int64) // 16528
    args = (bf(rows, 5376), table, bf(5376), table, table, idx, 1e-6)
    for op, width, count, mid, taper in (("OUT", 3584, 16, 16, 1), ("FC2", 7168, 14 if batch == 2 else 16, 8, 0)):
        layer = SimpleNamespace(weight=bf(5376, width), bias=None)
        assert catlass_fc1.install_mm(layer)
        x = bf(rows, width)

        def project():
            return tp.project_gated_peer(x, layer.weight, args, side, ctx, mm_fn=layer._h3_m25_mm)

        with patch.dict(os.environ, {f"H3_PEER_CHUNKS_B{batch}_{op}": str(count),
                                     f"H3_PEER_{op}_AIV": str(mid), f"H3_PEER_{op}_TAPER": str(taper)}):
            ref = project()
        overrides = [{}]
        if batch == 2 and op == "FC2" and cores == 24:
            overrides.append({"H3_PEER_CHUNKS_B2_FC2": "18", "H3_PEER_TAPER_FC2": "1"})
        for override in overrides:
            with patch.dict(os.environ, override):
                result = project()
            for expected, actual in zip(ref, result, strict=True):
                assert torch.isfinite(expected).all().item()
                assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
        del ref, result, expected, actual, x, layer
    torch.npu.synchronize()
    dist.barrier()
    print("TP2", cores, rank, "diff_bits=0", "peak_bytes", torch.npu.max_memory_allocated(), flush=True)
    ctx.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    _check_rank(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2)
