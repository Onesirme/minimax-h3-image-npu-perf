"""CPU contracts for TP2 pure text-to-image waves."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plugin'))

import image_wave as wave
import text_fusion
import vae_fusion


def test_rank_zero_draw_and_patchify(monkeypatch):
    monkeypatch.delenv("H3_WAVE_NOISE", raising=False)
    def patch(x, patch_size):
        assert patch_size == [1, 2, 2]
        return x.reshape(-1, 3, 1, 2, 2, 3, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(-1, 12)

    image = NS(_PATCH=(1, 2, 2), _LATENT_CHANNELS=3, minimax_h3_patchify_video_latent=patch)
    pipe = NS(_vae_group=object(), device="cpu")
    parsed = [dict(seed=s, canvas=(96, 64), generator_device="cpu") for s in (77, 17, 77)]
    work = Mock()
    send = Mock(return_value=work)
    for name, fn in dict(get_rank=lambda g: 0, get_world_size=lambda g: 2,
                         get_global_rank=lambda g, r: 4, broadcast=send).items():
        monkeypatch.setattr(wave.dist, name, fn)
    pending = wave._wave_noise(pipe, parsed, image)
    send.assert_called_once_with(pending[0], src=4, group=pipe._vae_group, async_op=True)
    work.wait.assert_not_called()
    parts = wave._noise_parts(pending, 3)
    work.wait.assert_called_once()
    for part, p in zip(parts, parsed):
        rng = torch.Generator(device="cpu").manual_seed(p["seed"])
        ref = torch.randn(1, 3, 1, 4, 6, generator=rng, dtype=torch.float32)
        assert torch.equal(part, patch(ref, [1, 2, 2]))
    buf = pipe._h3_noise_buffer
    wave._noise_parts(wave._wave_noise(pipe, parsed, image), 3)
    assert pipe._h3_noise_buffer is buf
    wave._noise_parts(wave._wave_noise(pipe, parsed[:2], image), 2)
    assert pipe._h3_noise_buffer.shape == (2, 3, 1, 4, 6)
    monkeypatch.setenv("H3_WAVE_NOISE", "0")
    assert wave._wave_noise(pipe, parsed, image) is None
    monkeypatch.delenv("H3_WAVE_NOISE")
    monkeypatch.setattr(wave.dist, "get_rank", lambda g: 1)
    monkeypatch.setattr(wave, "_cpu_noise", Mock(side_effect=AssertionError))
    assert wave._wave_noise(pipe, parsed, image)[0].shape == (18, 12)
    parsed[0]["generator_device"] = "npu"
    assert wave._wave_noise(pipe, parsed, image) is None


def test_wave_arguments_six_steps():
    pos = torch.tensor([1, 2, 5])
    rows = [torch.randn(2, 4), torch.randn(1, 4)]

    def build(**kw):
        assert kw["t_video"] == kw["t_audio"]
        x = torch.zeros(1, 7, 4)
        x[0, pos] = torch.cat(kw["video_rows"])
        return dict(x=x, unique_timesteps=torch.tensor(kw["t_video"][:1]),
                    img_pos_info={"position_ids": pos}, inverse_indices=torch.zeros(7))

    args = wave._wave_kwargs(build, [1, 2], rows, torch.empty(0), NS(MINIMAX_H3_IMGVID_COND_TIMESTEP=1), 0.)
    for step in range(6):
        if step:
            for r in rows:
                r.add_(0.125)
            wave._update_wave_kwargs(args, rows, step / 6)
        ref = build(t_video=[step / 6] * 2, t_audio=[step / 6] * 2, video_rows=rows)
        for k in ("x", "unique_timesteps", "inverse_indices"):
            assert torch.equal(args[k], ref[k])
        assert args["skip_mask_out_condition"] is True


def test_tail_padding_and_scratch_reuse():
    owner = NS()
    buffers = []
    for n in (16, 17, 31, 29, 28, 32):
        z = torch.randn(n, 2, 1, 4, 4)

        def fn(x):
            if 17 <= n < 32 and n % 4 != 0:
                assert x.shape[0] == 32 and not x[n:].count_nonzero()
                buffers.append(x.data_ptr())
            else:
                assert x is z
            return x + 1

        assert torch.equal(vae_fusion._aligned_decode(owner, fn, z), z + 1)
    assert len(set(buffers)) == 1


def test_static_mlp_nz_only():
    def proj(shape, device="npu"):
        return NS(weight=NS(shape=shape, device=NS(type=device), dtype=torch.bfloat16, data=2))

    mlp = NS(gate_up_proj=proj((25600, 5120)), down_proj=proj((5120, 12800)),
             qkv_proj=proj((5120, 5120)), o_proj=proj((5120, 4096)))
    npu = NS(get_npu_format=lambda w: w.data, npu_format_cast=Mock(return_value=29))
    text_fusion._install_mlp_nz(mlp, npu)
    text_fusion._install_mlp_nz(mlp, npu)
    assert mlp.gate_up_proj.weight.data == mlp.down_proj.weight.data == 29
    assert mlp.qkv_proj.weight.data == mlp.o_proj.weight.data == 2
    assert npu.npu_format_cast.call_count == 2
    mlp.down_proj = proj((5120, 12800), "cpu")
    mlp.gate_up_proj = proj((4096, 5120))
    text_fusion._install_mlp_nz(mlp, npu)
    assert npu.npu_format_cast.call_count == 2


def test_text_before_wave_noise(monkeypatch):
    import pytest

    module = "vllm_omni.diffusion.models.minimax_h3.batched_packing"
    monkeypatch.setitem(sys.modules, module, NS(minimax_h3_batched_forward_kwargs=None))
    calls = []

    class StopAfterNoise(Exception):
        pass

    def noise(*args):
        calls.append("noise")
        raise StopAfterNoise

    monkeypatch.setattr(wave, "text_pair", lambda *args: calls.append("text"))
    monkeypatch.setattr(wave, "_wave_noise", noise)
    with pytest.raises(StopAfterNoise):
        wave.denoise_pair(NS(device="cpu", _dit_rank=0), [], None)
    assert calls == ["text", "noise"]
