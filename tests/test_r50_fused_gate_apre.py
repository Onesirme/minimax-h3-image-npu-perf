"""R50 bit checks. The locked dual-rank probe also calls the comparison helpers."""
import os

import pytest
import torch

import ascendc_runtime
import catlass_fc1 as fc1
import catlass_qkv as qkv
import tp_overlap as tp
from test_r48_gate_p2p_apre import LENGTHS, same_bits


@pytest.mark.parametrize("batch", (1, 2, 3))
@pytest.mark.parametrize("full", (48, 40))
@pytest.mark.parametrize("fc2", (False, True))
def test_chunk_guard(batch, full, fc2):
    lengths = LENGTHS[:batch]
    spans = qkv._spans(lengths)
    state = dict(spans=spans)
    slices, _, _ = tp.peer_hbm_plan(sum(lengths), fc2, full)
    packed = tp._fused_spans(state, slices)
    assert packed is not None and len(packed) == 9
    for j, (s, _, hm, dst) in enumerate(spans):
        assert packed[3*j:3*j+3] == (s, hm, dst)
        for sl in slices:
            end = min(sl.stop, s + 2*hm)
            if end > max(sl.start, s + hm):
                assert end - 1 - hm < sl.start
    hm = spans[0][2]
    assert tp._fused_spans(state, [slice(0, hm)]) is not None
    assert tp._fused_spans(state, [slice(0, hm + 1)]) is None


def compare_outputs(expected, actual, spans, isolation=False):
    o0, y0, a0 = expected
    o, y, a = actual
    if not isolation:
        same_bits(o0, o, "o")
        same_bits(y0, y, "y")
        for j in range(4):
            same_bits(a0[j], a[j], f"ws_a[{j}]")
        return
    for j, (s, e, hm, dst) in enumerate(spans):
        if j != 1:
            same_bits(o0[s:e], o[s:e], f"img{j} o")
            same_bits(y0[s:e], y[s:e], f"img{j} y")
            same_bits(a0[:, dst:dst+hm], a[:, dst:dst+hm], f"img{j} ws_a")


def check_last(expected, actual, gate, r, g, idx):
    same_bits(expected, actual, "L49 peer sum")
    same_bits(gate(r, g, expected, idx), gate(r, g, actual, idx), "L49 indexed gate")


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires locked NPU and built ops")
@pytest.mark.parametrize("batch", (1, 2, 3))
@pytest.mark.parametrize("step", (1, 2))
@pytest.mark.parametrize("full", (48, 40))
@pytest.mark.parametrize("module", (fc1, qkv))
@torch.inference_mode()
def test_fused_gate_apre(batch, step, full, module, monkeypatch):
    import torch_npu

    monkeypatch.setenv(module.FLAG, "1")
    lib = ascendc_runtime.load()
    apre = module.load()
    assert lib is not None and apre is not None
    torch.npu.set_device(0)
    assert lib.aiv() >= full
    torch.manual_seed(503)
    lengths = LENGTHS[:batch]
    spans = qkv._spans(lengths)
    n = sum(lengths)
    cap = sum(sp[2] for sp in spans) + 128
    slices, mid, _ = tp.peer_hbm_plan(n, module is qkv, full)
    packed = tp._fused_spans(dict(spans=spans), slices)

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    r, local, peer = (rand(n, 5376) for _ in range(3))
    w = rand(5376)
    g, shift, scale = rand(batch, 3, 5376).unbind(1)
    idx = torch.cat([torch.full((ln,), j, dtype=torch.int32 if step == 1 else torch.int64)
                     for j, ln in enumerate(lengths)]).npu()

    def run(fused):
        o, y = torch.empty_like(r), torch.empty_like(r)
        a = r.new_full((4, cap, 2688), -31)
        for sl in slices:
            av = full if sl.stop == n else mid
            inputs = (r[sl], g, local[sl], w, shift, scale, idx[sl], o[sl])
            params = (peer[sl].data_ptr(), sl.stop-sl.start, step, 1e-6,
                      g.stride(0), shift.stride(0), scale.stride(0))
            if fused:
                lib.queued_gate_p2p_strassen(av, (*inputs, y, a), *params, sl.start, cap, packed)
            else:
                lib.queued_gate_p2p_peer(av, (*inputs, y[sl]), *params)
                for s, _, hm, dst in spans:
                    start = max(0, sl.start - s - hm)
                    end = min(hm, sl.stop - s - hm)
                    if end > start:
                        apre.strassen_apre((y, a), cap, s, dst, hm,
                                           full if module is qkv else av, start, end-start)
        return o, y, a

    expected = run(False)
    compare_outputs(expected, run(True), spans)
    if batch > 1:
        s, e = spans[1][:2]
        for t in (r, local, peer):
            t[s:e].mul_(100)
        compare_outputs(expected, run(True), spans, isolation=True)
