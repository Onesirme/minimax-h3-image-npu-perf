"""R56b2 V-slot reuse, dense attention capacity and VAE dispatch."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

PLUGIN = Path(__file__).resolve().parents[1] / "plugin"
sys.path.insert(0, str(PLUGIN))
import catlass_fa
import vae_ascendc


def test_fa261_wait_before_v_copy():
    source = (PLUGIN / "vae_fa261.cpp").read_text()
    loop = source.split("auto dst = outputs.DeQue<half>();", 1)[1]
    assert loop.index("CrossCoreWaitFlag(slot);") < loop.index("DataCopy(mem.values[")


@pytest.mark.parametrize("cores,used", [(0, 768), (-1, 768), (1, 9 * 384 + 1)])
def test_bsnd_rejects_unsafe_grid(monkeypatch, cores, used):
    lib = Mock()
    monkeypatch.setenv("H3_M12_MODE", "35124")
    monkeypatch.setattr(catlass_fa, "load", lambda: lib)
    monkeypatch.setattr(catlass_fa, "_core_counts", lambda *_: (24, cores))
    q = SimpleNamespace(shape=(1, 28, used, 128), device="cpu")
    assert catlass_fa.run_bsnd(q, q, q, q, used) is False
    lib.launch.assert_not_called()


@pytest.mark.parametrize("cubes", [0, 18, 20, 24])
def test_vae_cube_clamp(monkeypatch, cubes):
    lib = SimpleNamespace(aiv=lambda: 48, aic=lambda: 24)
    monkeypatch.setattr(vae_ascendc, "load", lambda: lib)
    monkeypatch.setitem(sys.modules, "torch_npu", Mock())
    monkeypatch.setattr(torch, "npu", Mock(current_device=lambda: 0), raising=False)
    limits = {"vector_core_num": 48, "cube_core_num": cubes}
    monkeypatch.setattr("ascendc_runtime.clamp_cores", lambda n, dev, key: min(n, limits[key]))
    ops = vae_ascendc.current_ops()
    if cubes == 0:
        assert ops is None
    else:
        assert ops.cubes == cubes and ops.tuned == (cubes in (20, 24))


@pytest.mark.parametrize("seq", [256, 261])
@torch.inference_mode()
def test_fa261_slot_reuse(seq):
    from test_m49c_vae_fa261 import psnr, reference

    ops = vae_ascendc.current_ops()
    assert ops is not None and ops.cubes in (20, 24)
    generator = torch.Generator().manual_seed(49)
    inputs = tuple(torch.randn(32, 16, seq, 64, dtype=torch.bfloat16, generator=generator)
                   for _ in range(3))
    ref = reference(*inputs)
    device_inputs = tuple(x.npu() for x in inputs)
    first = ops.fa261(*device_inputs).cpu()
    assert torch.isfinite(first).all()
    db = psnr(ref, first)
    assert db >= 74.0, (seq, db)
    for _ in range(16):
        repeat = ops.fa261(*device_inputs).cpu()
        assert torch.equal(first.view(torch.int16), repeat.view(torch.int16))
    print(f"FA261 S={seq} AIC={ops.cubes} PSNR={db} diff_bits=0 NaN=0 Inf=0")
