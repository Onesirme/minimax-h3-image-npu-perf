"""M38 per-image FC1 and QKV partial tiles."""
import os
from types import SimpleNamespace as NS

import pytest
import torch

import catlass_fc1 as fc1
import catlass_qkv as qkv
import image_wave
from test_r48_gate_p2p_apre import same_bits


LENGTHS = (16504, 16420, 16613)


@pytest.mark.parametrize("lengths", [(16384,), (16504,), (16505,), LENGTHS[:2], LENGTHS])
def test_compact_half_rows(lengths):
    rows = sum(lengths)
    layout = qkv._spans(lengths)
    token = image_wave._layout.set({rows: layout})
    try:
        for spans, alignment in ((fc1._resolve_spans(rows, bounded=True), 16),
                                 (qkv._prep_spans(rows, bounded=True), 1)):
            assert len(spans) == len(lengths)
            start = offset = 0
            for n, (s, e, hm, dst) in zip(lengths, spans):
                assert (s, e, dst) == (start, start + n, offset)
                assert hm % alignment == 0
                assert 0 <= 2 * hm - n < 2 * alignment
                start += n
                offset += hm
            assert offset <= 25344
    finally:
        image_wave._layout.reset(token)


def _check_planes(y, planes, spans):
    for s, e, hm, dst in spans:
        left, right = y[s:s+hm].float().chunk(2, 1)
        bottom = torch.zeros_like(y[s:s+hm])
        bottom[:e-s-hm].copy_(y[s+hm:e])
        a, b = bottom.float().chunk(2, 1)
        s1 = a + b
        s2 = s1 - left
        for i, expected in enumerate((s1, s2, left - a, right - s2)):
            same_bits(expected.bfloat16(), planes[i, dst:dst+hm], f"FC2 plane {i}")


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires locked NPU and built ops")
@pytest.mark.parametrize("mode", [None, 2, True])
@torch.inference_mode()
def test_partial_tiles_and_isolation(mode, monkeypatch):
    import torch_npu

    torch.npu.set_device(0)
    torch.manual_seed(38)
    module = fc1 if mode is None else qkv
    for m in (fc1, qkv):
        monkeypatch.setattr(m, "_strassen_ws", {})
    monkeypatch.setenv(module.FLAG, "1")
    monkeypatch.setenv(module.STRASSEN_FLAG, "1")
    lib = module.load()
    assert lib.STRASSEN_HALF_ALIGN == (16 if mode is None else 1)
    av = lib.aiv()

    def rand(n):
        return torch.randn(n, 5376, device="npu", dtype=torch.bfloat16)

    proj = NS(weight=rand(14336 if mode is None else 10752) * 0.01, bias=None)
    norm = NS(weight=proj.weight.new_ones(128), variance_epsilon=1e-6)
    layer = NS(fc1=proj, qkv_proj=proj, q_norm=norm, k_norm=norm)
    assert module.install(layer)
    prep = layer._h3_strassen_prep
    x = rand(sum(LENGTHS))
    table = x.new_ones((len(x), 96))
    requests = [(n, n - 24, (n + 127) // 128 * 128) for n in LENGTHS]
    spans = qkv._spans(LENGTHS, bounded=True)

    def project(z, incremental):
        state = prep("init", z, av)
        if incremental:
            for _, e, _, _ in spans:
                prep("chunk", state, z, e - 1, av)
                prep("chunk", state, z, e, av)
        else:
            prep("chunk", state, z, len(z), av)
        assert all(state["launched"])
        assert state["r_done"] == [sp[2] for sp in state["spans"]]
        z._h3_strassen_state = state
        if mode is None:
            planes = z.new_empty((4, state["total_hm"], 3584)) if incremental else None
            y = layer._h3_fc1(z, planes)
            if planes is not None:
                _check_planes(y, planes, state["spans"])
            return [(y[s:e],) for s, e, _, _ in spans]
        outputs = layer._h3_qkv_pack(z, table, requests, v_fp16=mode)
        for group, (n, used, _) in zip(outputs, requests):
            for i, value in enumerate(group):
                assert (value[:, :, (used if i else n):] == 0).all().item()
        return outputs

    token = image_wave._layout.set({len(x): spans})
    try:
        baseline = project(x, False)
        for changed in (None, 0, 1, 2):
            z = x.clone()
            if changed is not None:
                s, e = spans[changed][:2]
                z[s:e].mul_(100)
            result = project(z, True)
            for i, (a, b) in enumerate(zip(baseline, result)):
                if i != changed:
                    for ref, actual in zip(a, b):
                        same_bits(ref, actual, f"request {i}, changed={changed}")
        for group in project(x.sign() * 30, True):
            for value in group:
                assert torch.isfinite(value).all().item()
    finally:
        image_wave._layout.reset(token)
