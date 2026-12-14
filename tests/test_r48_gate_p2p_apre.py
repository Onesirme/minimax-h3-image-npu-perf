"""R47/R48 regression checks. The dual-die probe calls the check_* helpers under its lock."""
from unittest.mock import patch

import pytest
import torch

import catlass_fc1 as fc1
import catlass_qkv as qkv
import image_wave
import tp_overlap as tp


LENGTHS = (16528, 16784, 16528)


def same_bits(a, b, label):
    assert a.shape == b.shape and a.dtype == b.dtype
    x, y = a.view(torch.int16), b.view(torch.int16)
    if not torch.equal(x, y):
        # Include signed zeros. Keep failure diagnostics independent of NPU reductions.
        for left, right in zip(x.split(1024), y.split(1024)):
            if not torch.equal(left, right):
                l, r = left.cpu().int(), right.cpu().int()
                diff = (l ^ r) & 65535
                bits = sum(int(((diff >> i) & 1).sum()) for i in range(16))
                raise AssertionError(f"{label} first failing tile diff_bits={bits} "
                                     f"max_ulp={int((l - r).abs().max())}")


def test_r47_guards():
    assert [qkv._schedule(20, b) for b in (1, 2, 3)] == [(3, 4), (1, 6), (1, 6)]
    assert [qkv._schedule(24, b) for b in (1, 2, 3)] == [(2, 3)] * 3
    spans = [(0, 256, 128, 0)]
    ws = torch.empty((4, 128, 3584), dtype=torch.bfloat16)
    fc1._check_fc2_apre(ws, spans, (torch.empty(1),))
    with pytest.raises(ValueError, match="overlaps"):
        fc1._check_fc2_apre(ws, spans, (ws[0],))
    with pytest.raises(ValueError, match="contiguous BF16"):
        fc1._check_fc2_apre(ws[:, :-1], spans, (torch.empty(1),))
    token = image_wave._layout.set({65536: [(0, 16384)] * 4})
    try:
        assert fc1._resolve_spans(65536) is None
        assert qkv._prep_spans(65536) is None
    finally:
        image_wave._layout.reset(token)


def test_bit_check_includes_signed_zero():
    with pytest.raises(AssertionError, match="diff_bits=1 "):
        same_bits(torch.tensor([0.], dtype=torch.bfloat16),
                  torch.tensor([-0.], dtype=torch.bfloat16), "signed zero")


def check_gate(ref, candidate, args, loc, peer, av, spans, barrier):
    r, g, w, shift, scale, idx, eps = args
    original = torch.empty_like(r), torch.empty_like(r)
    current = torch.empty_like(r), torch.empty_like(r)

    def run(lib, out):
        lib.queued_gate_p2p_peer(av, (r, g, loc, w, shift, scale, idx, *out), peer,
                                 len(r), idx.element_size() // 4, eps, g.stride(0),
                                 shift.stride(0), scale.stride(0))

    barrier()
    run(ref, original)
    run(candidate, current)
    for name, a, b in zip(("o", "y"), original, current):
        same_bits(a, b, name)
    barrier()
    s, e = spans[1][:2]
    saved = r[s:e].clone(), loc[s:e].clone()
    r[s:e].mul_(100)
    loc[s:e].mul_(100)
    barrier()
    run(candidate, current)
    for j, (start, end, _, _) in enumerate(spans):
        if j != 1:
            for name, a, b in zip(("o", "y"), original, current):
                same_bits(a[start:end], b[start:end], f"img{j} {name}")
    barrier()
    r[s:e].copy_(saved[0])
    loc[s:e].copy_(saved[1])
    barrier()
    return lambda: run(ref, original), lambda: run(candidate, current)


def check_apre(lib, prep, x, spans, fc2, full):
    cap = sum(sp[2] for sp in spans)
    expected = x.new_empty((4, cap, 2688))
    for s, _, hm, dst in spans:
        lib.strassen_apre((x, expected), cap, s, dst, hm, full)
    slices, mid, _ = tp.peer_hbm_plan(len(x), fc2, full)

    def incremental(y, av):
        state = prep("init", y, full)
        assert state["spans"] == spans
        ws = state["ws"]["ws_a"][:, :cap]
        ws.fill_(float("nan"))
        for sl in slices:
            prep("chunk", state, y, sl.stop, av if sl.stop < len(x) else full)
            if "r_done" in state:
                assert state["r_done"] == [min(h, max(0, sl.stop - s - h)) for s, _, h, _ in spans]
        assert all(state["launched"])
        return ws

    for av in (mid, full):
        same_bits(expected, incremental(x, av), "ws_a")
    if len(spans) > 1:
        changed = x.clone()
        s, e = spans[1][:2]
        changed[s:e].mul_(100)
        actual = incremental(changed, mid)
        for j, (_, _, hm, dst) in enumerate(spans):
            if j != 1:
                same_bits(expected[:, dst:dst+hm], actual[:, dst:dst+hm], f"img{j} ws_a")


def check_r47(mlp, attn, x, spans, cores):
    total = sum(sp[2] for sp in spans)
    workspace = x.new_empty((4, total, 3584))
    plain = mlp._h3_fc1(x)
    fused = mlp._h3_fc1(x, workspace)
    same_bits(plain, fused, "FC1 SwiGLU")
    for s, _, hm, dst in spans:
        a0, a1 = plain[s:s+hm].float().chunk(2, 1)
        a2, a3 = plain[s+hm:s+2*hm].float().chunk(2, 1)
        s1 = a2 + a3
        s2 = s1 - a0
        for i, value in enumerate((s1, s2, a0 - a2, a1 - s2)):
            same_bits(value.bfloat16(), workspace[i, dst:dst+hm], f"FC2 plane {i}")

    reqs = [(e-s, e-s, (e-s+127)//128*128) for s, e, _, _ in spans]
    table = x.new_ones((len(x), 96))

    def project():
        prep = attn._h3_strassen_prep
        state = prep("init", x, 2 * cores)
        prep("chunk", state, x, len(x), 2 * cores)
        x._h3_strassen_state = state
        return attn._h3_qkv_pack(x, table, reqs, False)

    with patch.object(qkv, "_schedule", return_value=(3, 4) if cores == 20 else (2, 3)):
        ref = project()
    for a, b in zip(ref, project()):
        for name, u, v in zip("qkv", a, b):
            same_bits(u, v, name)


def _mock_prep(module, cores, y, monkeypatch):
    # Exercise the installed callback on CPU without launching a kernel.
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    import sys

    lib = Mock()
    lib.cores.return_value = cores
    lib.aiv.return_value = 2 * cores
    n = 14336 if module is fc1 else 10752
    w = NS(device=y.device, dtype=y.dtype, shape=(n, 5376), data=object())
    linear = NS(weight=w, bias=None)
    owner = NS(fc1=linear, qkv_proj=linear)
    ws = dict(ws_a=object(), ws_b=object(), cap_hm=25344)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(get_npu_format=lambda tensor: 2))
    monkeypatch.setattr(module, "load", lambda: lib)
    monkeypatch.setattr(module, "_get_strassen_ws", lambda *args: ws)
    monkeypatch.setattr(module, "pack_strassen", lambda raw: raw)
    monkeypatch.setenv(module.STRASSEN_FLAG, "1")
    assert module.install(owner)
    return owner._h3_strassen_prep, lib


@pytest.mark.parametrize("batch", (1, 2, 3))
@pytest.mark.parametrize("cores", (20, 24))
@pytest.mark.parametrize("module", (fc1, qkv))
def test_pair_boundaries(batch, cores, module, monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import MagicMock

    lengths = LENGTHS[:batch]
    spans = qkv._spans(lengths)
    n = sum(lengths)
    y = MagicMock(device=NS(type="npu"), dtype=torch.bfloat16, ndim=2, shape=(n, 5376))
    y.__len__.return_value = n
    y.data_ptr.return_value = 123
    y.is_contiguous.return_value = True
    prep, lib = _mock_prep(module, cores, y, monkeypatch)
    slices, mid, full = tp.peer_hbm_plan(n, module is qkv, cores * 2)
    token = image_wave._layout.set({n: spans})
    try:
        state = prep("init", y, full)
        assert state["spans"] == spans
    finally:
        image_wave._layout.reset(token)
    expected = []
    done = [0] * batch
    for sl in slices:
        av = full if module is qkv or sl.stop == n else mid
        # Receiving the same completion twice must not relaunch old pairs.
        for _ in range(2):
            prep("chunk", state, y, sl.stop, av)
        for i, (s, e, hm, dst) in enumerate(spans):
            ready = min(hm, max(0, sl.stop - s - hm))
            if ready > done[i]:
                assert s + hm + ready <= min(e, sl.stop)
                expected.append((s, dst, hm, av, done[i], ready - done[i]))
                done[i] = ready
        assert state["r_done"] == done
        assert state["launched"] == [pos == sp[2] for pos, sp in zip(done, spans)]
    assert all(state["launched"])
    assert [call.args[2:] for call in lib.strassen_apre.call_args_list] == expected
