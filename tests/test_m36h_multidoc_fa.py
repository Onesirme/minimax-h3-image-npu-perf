"""M12 document boundaries, fallback, exact NPU parity and isolation."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import catlass_fa as fa
from dit_io import fuse_qkv_pack


LENGTHS = (16504, 16420, 16612)
HEADS, D = 28, 128


def requests(lengths, varied=False):
    result = []
    for i, s in enumerate(lengths):
        total = s + 8 * (i + 1)
        stride = (total + 255) // 256 * 256
        result.append((total, s, stride + (256 * i if varied else 0)))
    return result


def tensors(req, device):
    groups = []
    for _, _, stride in req:
        shape = (1, HEADS, stride, D)
        q = torch.empty(shape, dtype=torch.bfloat16, device=device)
        groups.append((q, torch.empty_like(q), torch.empty_like(q, dtype=torch.float16)))
    out = groups[0][0].new_empty((sum(r[0] for r in req), HEADS, D))
    return groups, out


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setenv("H3_M12_FA", "1")
    monkeypatch.setenv("H3_M12_MODE", "35124")
    monkeypatch.setenv("H3_CATLASS_QKV_PACK", "1")
    monkeypatch.setattr(fa, "_ws", {})
    monkeypatch.setattr(fa, "_seen", set())


@pytest.mark.parametrize("lengths", [LENGTHS[:2], LENGTHS, LENGTHS + (16384,)])
@pytest.mark.parametrize("cores", [20, 24])
def test_one_launch(monkeypatch, lengths, cores):
    lib = Mock()
    lib.cores.return_value = cores
    monkeypatch.setattr(fa, "load", lambda: lib)
    req = requests(lengths, varied=True)
    groups, out = tensors(req, "meta")
    assert fa.run_bsnd_batch(groups, out, req)
    lib.launch.assert_not_called()
    lib.launch_batch.assert_called_once()
    docs, ws, heads, grid = lib.launch_batch.call_args.args
    assert grid == cores
    assert heads == HEADS and len(docs) == len(req)
    assert ws.numel() == cores * 4 * 3 * D * (4 * 512 + 4 * D)
    offset = 0
    for doc, group, (total, used, stride) in zip(docs, groups, req, strict=True):
        assert all(a is b for a, b in zip(doc[:3], group, strict=True))
        assert doc[3].storage_offset() == offset * HEADS * D
        assert len(doc[3]) == total
        assert doc[4:] == (used, stride, total)
        offset += total
    assert fa.run_bsnd_batch(groups, out, req)
    assert lib.launch_batch.call_args.args[1] is ws


@pytest.mark.parametrize("lengths", [(16504,), (512, 16504), (16504,) * 5])
def test_sequential_fallback(monkeypatch, lengths):
    lib = Mock()
    lib.cores.return_value = 20
    monkeypatch.setattr(fa, "load", lambda: lib)
    req = requests(lengths)
    groups, out = tensors(req, "meta")
    assert fa.run_bsnd_batch(groups, out, req)
    lib.launch_batch.assert_not_called()
    assert lib.launch.call_count == len(req)
    for call, (total, used, stride) in zip(lib.launch.call_args_list, req, strict=True):
        assert call.args[1:] == (used, stride, HEADS, 35124, 20)


@pytest.fixture(scope="module")
def limited_device():
    # The locked NPU test runner puts the prebuilt extension on PYTHONPATH.
    if not os.getenv("H3_M36H_TEST_CORES"):
        pytest.skip("requires an exclusive NPU run and prebuilt M12 extension")
    import torch_npu
    import _m12
    cores = int(os.environ["H3_M36H_TEST_CORES"])
    device = torch_npu.npu
    device.set_device(0)
    device.set_device_limit(0, cube_num=cores, vector_num=2 * cores)
    assert device.get_device_limit(0) == dict(cube_core_num=cores, vector_core_num=2 * cores)
    assert fa._core_counts(_m12, 0)[1] == cores
    return device, _m12


@pytest.fixture
def npu(monkeypatch, limited_device):
    device, extension = limited_device
    monkeypatch.setattr(fa, "_lib", extension)
    torch.manual_seed(36128)
    return device


def fill(groups):
    for q, k, v in groups:
        for t in (q, k, v):
            x = torch.randn(t.shape, device=t.device).clamp_(-30, 30)
            x[:, :, ::503, 0] = 30
            x[:, :, ::509, 1] = -30
            if t is q:
                x.mul_(D ** -0.5)
            t.copy_(x)


def sequential(groups, out, req):
    out.fill_(float("nan"))
    offset = 0
    for group, (total, used, _) in zip(groups, req, strict=True):
        assert fa.run_bsnd(*group, out[offset:offset+used], used)
        out[offset+used:offset+total].zero_()
        offset += total


@pytest.mark.parametrize("lengths", [LENGTHS, LENGTHS[:2], LENGTHS[:1], (16504,) * 3,
                                     LENGTHS + (16384,), (513, 1025, 1537, 2049)])
def test_exact_and_isolated(npu, lengths):
    req = requests(lengths, varied=True)
    groups, out = tensors(req, "npu")
    fill(groups)
    ref = torch.empty_like(out)
    sequential(groups, ref, req)
    out.fill_(float("nan"))
    assert fa.run_bsnd_batch(groups, out, req)
    nan, inf = out.isnan().sum().item(), out.isinf().sum().item()
    diff = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
    print("stress_pm30", lengths, "nan", nan, "inf", inf, "different_bf16", diff, flush=True)
    assert nan == inf == diff == 0
    offset = 0
    for total, used, _ in req:
        assert not out[offset+used:offset+total].view(torch.int16).ne(0).any().item()
        offset += total
    for i, group in enumerate(groups):
        for t in group:
            t.neg_()
        out.fill_(float("nan"))
        assert fa.run_bsnd_batch(groups, out, req)
        for t in group:
            t.neg_()
        offset = 0
        changed = []
        for total, used, _ in req:
            span = slice(offset, offset + total)
            changed.append((out[span].view(torch.int16) != ref[span].view(torch.int16)).sum().item())
            assert not out[offset+used:offset+total].view(torch.int16).ne(0).any().item()
            offset += total
        print("mutated", i, "different_bf16", changed, flush=True)
        assert changed[i] > 0 and sum(changed) == changed[i]


def test_fuse_qkv_pack(npu, monkeypatch):
    req = requests(LENGTHS)
    groups, ref = tensors(req, "npu")
    fill(groups)
    sequential(groups, ref, req)
    spans = []
    offset = 0
    for total, used, _ in req:
        spans.append((offset, offset + total, used, None))
        offset += total
    x = ref.new_empty((offset, 5376))
    table = ref.new_empty((offset, 96))
    attn = SimpleNamespace(_h3_qkv_pack=Mock(return_value=groups))
    batch = Mock(wraps=fa.run_bsnd_batch)
    monkeypatch.setattr(fa, "run_bsnd_batch", batch)
    result = fuse_qkv_pack(attn, x, table, spans, None)
    attn._h3_qkv_pack.assert_called_once_with(x, table, req, v_fp16=2)
    batch.assert_called_once()
    assert torch.equal(result.view(torch.int16), ref.view(torch.int16))
    batch.side_effect = lambda *args: False
    fallback = fuse_qkv_pack(attn, x, table, spans, None)
    assert torch.equal(fallback.view(torch.int16), ref.view(torch.int16))
