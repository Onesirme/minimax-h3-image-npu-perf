"""R21 BF16 NZ GEMMs. Tier-0 measures GEMM only, without communication."""
import json
import os
from pathlib import Path

import torch
import torch_npu

import pad256


OPS = {"qkv": (5376, 10752), "out_proj": (3584, 5376),
       "fc1": (5376, 14336), "fc2": (7168, 5376)}


def project_chunks(x, weight, reduce_async, chunks):
    # Keep the output alive until HCCL finishes all disjoint row ranges.
    size = (len(x) + chunks * 256 - 1) // (chunks * 256) * 256
    pad = pad256.enabled(x)
    out = x.new_empty((pad256.aligned(len(x)) if pad else len(x), weight.shape[0]))
    pending = []
    try:
        for rows, local in zip(x.split(size), out.split(size)):
            if pad and len(rows) % 256:
                pad256.mm_tail(rows, weight, local, "out_proj" if x.shape[1] == 3584 else "fc2")
                local = local[:len(rows)]
            else:
                torch.mm(rows, weight.t(), out=local)
            pending.append(reduce_async(local))
    finally:
        for work in pending:
            work.wait()
    return out[:len(x)] if pad else out


class Local:
    def wait(self):
        pass


def timing(fn):
    for _ in range(2):
        fn()
    torch.npu.synchronize()
    a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(8):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / 8


def measure(name, batch):
    m = 16528 * batch
    k, n = OPS[name]
    opts = dict(dtype=torch.bfloat16, device="npu")
    weight = torch_npu.npu_format_cast(torch.randn(n, k, **opts), 29)
    x = torch.randn(m, k, **opts)
    wt = weight.t()
    full = pad256.gate_output(x)
    full.copy_(x)
    direct = full._h3_fc1_padded
    work = torch.empty_like(direct)
    local = Local()

    def copy_mm():
        work[:m].copy_(x)
        work[m:].zero_()
        return torch.mm(work, wt)[:m]

    def cat_mm():
        return torch.mm(pad256.cat_rows(x), wt)[:m]

    def direct_mm():
        # The gate already wrote x, only tail initialization is charged here.
        direct[m:].zero_()
        return torch.mm(direct, wt)[:m]

    def qkv(pad):
        # Production packs each image independently, including the shared B>1 output.
        y = x.new_empty((pad256.aligned(m) if batch == 1 and pad else m, n))
        for i in range(0, m, 16528):
            for j in range(0, 16528, 4352):
                start, stop = i + j, i + min(j + 4352, 16528)
                if pad and (stop - start) % 256:
                    dst = y[start:] if batch == 1 else y[start:stop]
                    pad256.mm_tail(x[start:stop], weight, dst, name)
                else:
                    torch.mm(x[start:stop], wt, out=y[start:stop])
        return y[:m]

    def production():
        if name == "qkv":
            return qkv(pad256.enabled(x))
        if name == "fc1":
            return direct_mm() if pad256.enabled(x) else torch.mm(x, wt)
        return project_chunks(x, weight, lambda _: local, 8)

    def check(ref, fn, kind):
        y = fn()
        assert y.shape == ref.shape and y.dtype == ref.dtype
        diff = max((a.float() - b.float()).abs().max().item()
                   for a, b in zip(ref.split(4096), y.split(4096)))
        print("CHECK", name, batch, kind, "max_abs_diff", diff, flush=True)
        return diff

    scale = 300 / batch
    result = dict(op=name, batch=batch, m=m, padded=pad256.aligned(m))
    os.environ["H3_PAD_256"] = "0"
    ref = production()
    result["before_ms300"] = timing(production) * scale
    os.environ["H3_PAD_256"] = "1"
    result["max_abs_diff"] = check(ref, production, "production")
    result["after_ms300"] = timing(production) * scale
    result["saving_ms300"] = result["before_ms300"] - result["after_ms300"]
    del ref
    # Compare whole-matrix layouts separately from the actual chunk dispatch.
    raw = lambda: torch.mm(x, wt)
    ref = raw()
    result["full_raw_ms300"] = timing(raw) * scale
    for kind, fn in (("cat", cat_mm), ("reuse_copy", copy_mm), ("direct", direct_mm)):
        result[kind + "_diff"] = check(ref, fn, kind)
        result[kind + "_ms300"] = timing(fn) * scale
    print("ROW", json.dumps(result), flush=True)
    return result


@torch.no_grad()
def run_tier0(bench_ms, cos_sim, S, PAD, H, HEADS, D):
    torch.manual_seed(21)
    torch.npu.config.allow_internal_format = True
    rows = [measure(name, b) for b in (1, 3) for name in OPS]
    totals = {b: sum(r["saving_ms300"] for r in rows if r["batch"] == b) for b in (1, 3)}
    fc1_parity = all(r["max_abs_diff"] == r["direct_diff"] == 0.0 for r in rows if r["op"] == "fc1")
    result = dict(rows=rows, totals=totals, fc1_parity=fc1_parity, peak_bytes=torch.npu.max_memory_allocated(),
                  r21_b3_saving_ms=totals[3])
    Path(os.environ["D"], "tier0.json").write_text(json.dumps(result, indent=2))
    print("RESULT_JSON:" + json.dumps(result), flush=True)
    assert fc1_parity, [r for r in rows if r["op"] == "fc1"]
    return rows
