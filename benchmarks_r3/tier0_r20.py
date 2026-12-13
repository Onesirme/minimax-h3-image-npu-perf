"""R20 production-stride GateNorm, chunked pack and laser unpack parity."""
from ctypes import c_float
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch_npu

import ascendc_runtime as rt
import gate_pad
import laser_io
from dit_rope import rotate_pack_into

EPS = 1e-6


def diff(a, b):
    delta = (a.float() - b.float()).abs()
    maximum = delta.max().item()
    assert np.isfinite(maximum)
    count = (delta != 0).int().sum().item()
    raw = sig = 0
    if count:
        def ordered(x):
            v = x.view(torch.int16).numpy().astype(np.int32)
            return np.where(v < 0, -32768 - v, v)
        for x, y in zip(a.flatten().split(4194304), b.flatten().split(4194304)):
            x, y = x.cpu(), y.cpu()
            distance = np.abs(ordered(x) - ordered(y))
            raw = max(raw, int(distance.max()))
            distance[np.abs(x.float().numpy() - y.float().numpy()) <= 1e-4] = 0
            sig = max(sig, int(distance.max()))
    return dict(max_abs_diff=maximum, nonzero=count, max_ulp_raw=raw, max_ulp_sig=sig)


def timing(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(10):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / 10


@torch.no_grad()
def run_tier0(bench_ms, cos_sim, S, PAD, H, HEADS, D):
    torch.manual_seed(16)
    rows = []
    n, used, pad, width = 16528, 16504, 16640, 5376
    assert rt.load() is not None, repr(rt._error)

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    def check(name, ref, native, slices):
        os.environ["H3_ASCENDC"] = "0"
        a = ref()
        torch.npu.synchronize()
        os.environ["H3_ASCENDC"] = "1"
        b = native()
        torch.npu.synchronize()
        for start, length in slices:
            pairs = zip(a, b, strict=True)
            stats = [diff(x[:, :, start:start+length], y[:, :, start:start+length])
                     if name == "pack" else diff(x, y) for x, y in pairs]
            record = dict(op=name, start=start, length=length, outputs=stats,
                          max_abs_diff=max(s["max_abs_diff"] for s in stats),
                          max_ulp_sig=max(s["max_ulp_sig"] for s in stats))
            print("PARITY", json.dumps(record), flush=True)
            rows.append(record)
            if name == "gate":
                assert record["max_ulp_sig"] <= 1, record
            else:
                assert record["max_abs_diff"] == 0, record
        os.environ["H3_ASCENDC"] = "0"
        old = timing(ref)
        os.environ["H3_ASCENDC"] = "1"
        new = timing(native)
        print("TIMING", name, old, new, flush=True)
        for row in rows:
            if row["op"] == name:
                row.update(triton_ms=old, ascendc_ms=new)

    def gate():
        m = 6176
        h, s, g, *_ = rand(9, 6 * width).chunk(6, dim=1)
        idx = torch.randint(9, (m,), device="npu", dtype=torch.int64)
        args = (rand(m, width), g, rand(m, width), rand(width), h, s, idx)
        print("GATE", m, idx.dtype, g.stride())
        ref = tuple(torch.empty_like(args[0]) for _ in range(2))
        out = tuple(torch.empty_like(args[0]) for _ in range(2))
        def native():
            assert rt.run("gate", args + out, m, 2, c_float(EPS))
            return out
        check("gate", lambda: gate_pad.padded_norm_into(*args, EPS, *ref), native, [(0, m)])

    def pack():
        x, qw, kw, table = rand(n, 10752), rand(128), rand(128), rand(n, 96)
        q, k, _ = x.view(n, 84, 128).chunk(3, 1)
        ref = tuple(x.new_empty((1, 28, pad, 128), dtype=t)
                    for t in (torch.bfloat16, torch.bfloat16, torch.float16))
        out = tuple(torch.empty_like(z) for z in ref)
        size = (n + 1023) // 1024 * 256
        chunks = [(i, min(size, pad-i)) for i in range(0, n, size)]
        def triton():
            for start, count in chunks:
                for z, w, dst, length in ((q, qw, ref[0], n), (k, kw, ref[1], used)):
                    norm = torch_npu.npu_rms_norm(z[start:start+count], w, epsilon=EPS)[0]
                    rotate_pack_into(norm, table, dst, start, length, count)
                laser_io.pack_v_chunk(x, ref[2], start, used, count)
            return ref
        def native():
            for start, count in chunks:
                assert rt.run("pack", (x, qw, kw, table) + out, start, count, n, used, pad, c_float(EPS))
            return out
        check("pack", triton, native, chunks)

    gate()
    pack()
    x = rand(1, 28, pad, 128)
    def unpack():
        return (laser_io.unpack(x, n, 64),)
    check("unpack", unpack, unpack, [(0, n)])
    assert rt._active == {"gate", "pack", "unpack"}
    result = dict(rows=rows, peak_bytes=torch.npu.max_memory_allocated(),
                  r20_max_ulp_sig=max(r["max_ulp_sig"] for r in rows))
    Path(os.environ["D"], "tier0.json").write_text(json.dumps(result, indent=2))
    print("RESULT_JSON:" + json.dumps(result), flush=True)
    return rows
