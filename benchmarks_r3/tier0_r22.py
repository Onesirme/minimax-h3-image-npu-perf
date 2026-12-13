"""Compare the two production chunk geometries before the TP2 reduction."""
import json
import os
from pathlib import Path

import torch
import torch_npu
from tp_overlap import adaptive_chunks, project_chunks


class Local:
    def wait(self):
        pass


@torch.no_grad()
def run_tier0(bench_ms, cos_sim, S, PAD, H, HEADS, D):
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(22)
    assert adaptive_chunks(16528, 12) == 4
    assert adaptive_chunks(49584, 12) == 12
    rows = 49584
    local = Local()
    diffs = {}
    for op, k in (("out_proj", 3584), ("fc2", 7168)):
        x = torch.randn(rows, k, device="npu", dtype=torch.bfloat16)
        weight = torch_npu.npu_format_cast(x.new_empty((5376, k)).normal_(), 29)
        a = project_chunks(x, weight, lambda _: local, 8)
        b = project_chunks(x, weight, lambda _: local, 12)
        diffs[op] = (a.float() - b.float()).abs().max().item()
        del x, weight, a, b
    result = dict(name="r22_chunks_8_12", rows=rows, diffs=diffs, max_abs_diff=max(diffs.values()))
    Path(os.environ["R21_OUT"], "chunks.json").write_text(json.dumps(result))
    print("RESULT_JSON:" + json.dumps(result), flush=True)
    return [result]
