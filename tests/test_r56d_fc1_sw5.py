"""Guard both FC1 launch schedules, including the fused FC2 A-pre path."""
from pathlib import Path

import pytest


@pytest.mark.parametrize("suffix, flag", [("", ""), ("_apre", ", true")])
def test_fc1_swizzle_dispatch(suffix, flag):
    source = (Path(__file__).resolve().parents[1] / "plugin" / "m9_fc1.cpp").read_text()
    body = source.split(f'int m9_strassen_fc1{suffix}(', 1)[1].split("\n}", 1)[0]
    small, large = body.split("if (cores <= 20)", 1)[1].split("else", 1)
    for branch, swizzle in ((small, 6), (large, 5)):
        assert branch.count("strassen_fc1_swiglu_spans<") == 1
        assert f"strassen_fc1_swiglu_spans<2, {swizzle}{flag}><<<cores," in branch
