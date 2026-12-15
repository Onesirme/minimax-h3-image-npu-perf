"""Zero-drain Strassen FC1/QKV/APRE border verification across 20 and 24 AIC.

When R57F_BASE points to prebuilt baseline extensions, also asserts 0-bit XOR
parity against that baseline; otherwise verifies finite non-degenerate output
and 0-bit run-to-run determinism across all border row counts.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_m51_preload_fc1_qkv import Projection, fc, load_pair, qkv, set_limit


def load_kernels(cores):
    import torch_npu  # noqa: F401

    set_limit(cores)
    candidate = (fc.load(), qkv.load())
    assert all(candidate)
    base_env = os.environ.get("R57F_BASE")
    if not base_env:
        return None, candidate
    base = Path(base_env).resolve()
    reference = load_pair(base)
    mapped = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
              if line.endswith("_ops.so")}
    for prefix, lib in zip(("m9", "r24"), candidate):
        assert Path(lib.__file__).resolve().with_name(prefix + "_ops.so") in mapped
        assert any(p.parent == base and p.name.startswith(prefix) for p in mapped)
    return reference, candidate


def check_projection(case, reference, candidate):
    case.tile = case.x.new_empty((case.cores, 4, 128, 256))
    case.run(reference if reference is not None else candidate)
    gold = [t.clone() for t in case.outputs]
    for t in case.outputs:
        t.fill_(float("nan"))
    case.run(candidate)
    nonzero_xor_words = 0
    for expected, actual in zip(gold, case.outputs):
        a, b = expected.view(torch.int16), actual.view(torch.int16)
        if not torch.equal(a, b):
            nonzero_xor_words += (a.cpu() ^ b.cpu()).count_nonzero().item()
        assert torch.isfinite(actual).all().item(), (case.op, case.batch, case.rows)
        assert float(actual.float().abs().max().item()) > 0.0, (case.op, case.batch, case.rows)
    print(case.cores, case.op, case.batch, case.rows,
          f"nonzero_xor_words={nonzero_xor_words} NaN=0 Inf=0", flush=True)
    assert nonzero_xor_words == 0


@torch.no_grad()
def verify(cores):
    reference, candidate = load_kernels(cores)
    for op in ("FC1", "QKV", "APRE"):
        for batch in (1, 2, 3):
            for rows in (257, 259, 273, 16528):
                case = Projection(op, batch, cores, candidate, rows)
                last = (case.hm - 1) // 128 * 128
                empty_bottom = rows == 257 or (rows == 259 and op != "QKV")
                assert (rows <= case.hm + last) == empty_bottom
                check_projection(case, reference, candidate)
                del case


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires locked NPU and prebuilt kernels")
@pytest.mark.parametrize("cores", (20, 24))
def test_zero_drain(cores):
    env = dict(os.environ, **{fc.FLAG: "1", qkv.FLAG: "1"})
    subprocess.run([sys.executable, __file__, str(cores)], env=env, check=True)


if __name__ == "__main__":
    verify(int(sys.argv[1]))
