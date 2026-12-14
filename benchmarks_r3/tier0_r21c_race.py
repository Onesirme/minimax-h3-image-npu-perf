"""Queue-order regression for production mm -> side-stream pack -> main."""
from ctypes import c_float
import json
import os
from pathlib import Path

import torch
import torch_npu

import ascendc_runtime as rt
from dit_io import pipelined_qkv_pack
from dit_rope import rotate_pack_into
from laser_io import pack_v_chunk


def timed(fn):
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(20):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / 20


@torch.no_grad()
def run_tier0(bench_ms, cos_sim, S, PAD, H, HEADS, D):
    assert os.environ["TASK_QUEUE_ENABLE"] == "1"
    assert rt.load() is not None, repr(rt._error)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(21)
    n, used, pad, eps = 16528, 16504, 16640, 1e-6
    size = (n + 1023) // 1024 * 256
    chunks = [(i, min(size, pad-i)) for i in range(0, n, size)]
    side = torch.npu.Stream()

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="npu")

    weight = torch_npu.npu_format_cast(rand(10752, 5376), 29)
    qw, kw, table = rand(128), rand(128), rand(n, 96)
    packed = torch.empty((n, 10752), dtype=torch.bfloat16, device="npu")
    q, k, _ = packed.view(n, 84, 128).chunk(3, 1)
    ref = tuple(torch.empty((1, 28, pad, 128), device="npu", dtype=t)
                for t in (torch.bfloat16, torch.bfloat16, torch.float16))

    def triton():
        for start, count in chunks:
            for z, w, dst, length in ((q, qw, ref[0], n), (k, kw, ref[1], used)):
                normalized = torch_npu.npu_rms_norm(z[start:start+count], w, epsilon=eps)[0]
                rotate_pack_into(normalized, table, dst, start, length, count)
            pack_v_chunk(packed, ref[2], start, used, count)

    def no_fallback(*args):
        raise AssertionError("production pack fell back to Triton")

    # Compile the reference before the unsynchronized region.
    packed.zero_()
    triton()
    torch.npu.synchronize()
    diffs = []
    for _ in range(20):
        x = rand(n, 5376)
        out, raw = pipelined_qkv_pack(x, weight, table, qw, kw, no_fallback,
                                      side, used, packed=packed, eps=eps)
        # Main waits on side in pipelined_qkv_pack. Compare this exact mm result.
        triton()
        diffs.append(torch.stack([(a.float() - b.float()).abs().amax()
                                  for a, b in zip(out, ref, strict=True)]))
    values = torch.stack(diffs).cpu().tolist()
    for i, d in enumerate(values, 1):
        print("ASYNC", i, "qkv_max_abs_diff", d, flush=True)
    assert values == [[0.0, 0.0, 0.0]] * 20, values

    def queued():
        for start, count in chunks:
            assert rt.run("pack", (packed, qw, kw, table) + out, start, count, n, used, pad, c_float(eps))

    queued()
    triton_ms, pack_ms = timed(triton), timed(queued)
    result = dict(task_queue_enable=os.environ["TASK_QUEUE_ENABLE"], iterations=20,
                  max_abs_diff=max(map(max, values)), qkv_diffs=values, triton_ms=triton_ms,
                  pack_ms=pack_ms, saving_300_ms=(triton_ms - pack_ms) * 300,
                  peak_bytes=torch.npu.max_memory_allocated())
    Path(os.environ["D"], "race.json").write_text(json.dumps(result))
    print("RESULT_JSON:" + json.dumps(result), flush=True)
    return [dict(op="r21c_async_pack", **result)]
