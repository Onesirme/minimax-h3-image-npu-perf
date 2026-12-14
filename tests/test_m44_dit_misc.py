"""R52 image-wave embedding and boundary norm regression checks."""

import copy
import math
import os
from types import SimpleNamespace

import pytest
import torch

from test_step_fast import FakeModel, install_step_fast


@torch.no_grad()
def test_padded_image_wave(monkeypatch):
    monkeypatch.setenv("H3_STEP_FAST", "1")
    reference = FakeModel()
    model = copy.deepcopy(reference)
    project = model.video_patch_proj

    def check_fp32(x):
        out, bias = project(x)
        assert x.dtype == model.proj_w.dtype == out.dtype == torch.float32
        return out, bias

    model.video_patch_proj = check_fp32
    install_step_fast(model)
    args = dict(x=torch.randn(1, 16, 4), audio_x=torch.zeros(1, 16, 4),
                prompt_embeds=torch.randn(6, 8, dtype=torch.bfloat16),
                img_pos_info=torch.tensor([3, 4, 5, 6, 11, 12, 13, 14]),
                text_pos_info=torch.tensor([0, 1, 2, 8, 9, 10]),
                audio_pos_info=torch.empty(0, dtype=torch.long),
                img_position_ids=torch.randint(0, 10, (1, 16, 3)))
    for i in range(6):
        args["unique_timesteps"] = torch.tensor([i / 6])
        actual = model.forward(pdd_step=i, **args)[0]
        expected = reference.forward(pdd_step=i, **args)[0]
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert not actual[[7, 15]].count_nonzero()
        if i:
            other = slice(0, 8) if i % 2 else slice(8, 16)
            assert torch.equal(actual[other].view(torch.int16), previous[other].view(torch.int16))
        previous = actual
        doc = (i + 1) % 2
        args["x"][:, doc * 8:doc * 8 + 8].mul_(2)
        args["prompt_embeds"][doc * 3:doc * 3 + 3].neg_()
    assert model.refiner_calls == 6


@pytest.mark.skipif(os.getenv("H3_TEST_4K") != "1", reason="requires Ascend NPU")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.no_grad()
def test_boundary_norm(dtype):
    import torch_npu
    from vllm_omni.diffusion.layers import indexed_modulation as ops
    from ascendc_runtime import load
    from block_chain import _boundary

    lib = load()
    width, rows = 5376, 512
    def rand(n, d=width):
        return torch.randn(n, d, dtype=torch.bfloat16, device="npu")

    norm = SimpleNamespace(weight=rand(1)[0], variance_epsilon=1e-5)
    x, branch = rand(rows * 3), rand(rows * 3)
    idx = torch.arange(3, dtype=dtype).repeat_interleave(rows).npu()
    shift, scale, gate = rand(3, width * 3).chunk(3, dim=1)
    for final in (False, True):
        if final:
            s, t = shift[:1], scale[:1]
            r = ops.indexed_gate(x, gate, branch, idx)
            h = torch_npu.npu_rms_norm(r, gamma=norm.weight, epsilon=norm.variance_epsilon)[0]
            ref = ops.indexed_scale_shift_(h, s, t, torch.zeros_like(idx)).float()
            extra = (gate, branch)
        else:
            s, t = shift, scale
            ref = ops.rms_norm_indexed_scale_shift(x, norm.weight, s, t, idx, norm.variance_epsilon)
            extra = ()
        result = _boundary(lib, x, norm, s, t, idx, *extra)
        assert result.dtype == ref.dtype and torch.isfinite(result).all()
        mse = (result.float() - ref.float()).square().mean().item()
        assert mse == 0 or 10 * math.log10(ref.abs().max().item() ** 2 / mse) >= 70
        for doc in range(3):
            changed = x.clone()
            changed.chunk(3)[doc].mul_(100)
            y = _boundary(lib, changed, norm, s, t, idx, *extra)
            for i, (a, b) in enumerate(zip(y.cpu().chunk(3), result.cpu().chunk(3))):
                if i != doc:
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
