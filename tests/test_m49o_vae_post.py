"""Full-size TP2 image postprocessing checks and two-rank ABBA."""
import os
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import dual_die
import image_wave as wave
import vae_fusion as fusion

FULL = dict(canvas=(4096, 4096), width=4096, height=4096)


def test_placement_and_odd_tail():
    original = torch.arange(441 * 6).view(441, 1, 3, 1, 1, 2)
    packed = torch.empty_like(original)
    for base in range(0, 441, 64):
        part = original[base:base + 64]
        even = part[::2].contiguous()
        odd = torch.full_like(even, -1)
        odd[:len(part) // 2].copy_(part[1::2])
        dual_die._place_pair(packed, base, len(part), even, odd)
    assert torch.equal(original, packed)


def test_rgb_offsets():
    offsets = fusion._rgb_offsets(torch.device("cpu"))
    chw = torch.arange(3072, dtype=torch.int32).view(3, 4, 256)
    assert torch.equal(offsets, chw.permute(1, 2, 0).flatten() * 4)


def test_wave_scope_and_resize():
    class Model:
        def decode_latent(self, latent, **kwargs):
            if dual_die.post_owner.get() is self:
                raise dual_die.StitchedRGB(torch.full((1, 1, 2, 3), 37, dtype=torch.uint8))
            return torch.zeros(1, 3, 1, 2)

    pipeline = SimpleNamespace(vae=Model(), _vae_group=None, _vae_cuda_graph=False)
    image = SimpleNamespace(minimax_h3_quantize_image=lambda x: x.byte(),
                            minimax_h3_resize_image_output=lambda x, w, h: x)
    with patch.object(wave, "_latent", return_value=None), patch.dict(os.environ, H3_VAE_POST="1"):
        assert torch.all(wave.decode(pipeline, None, FULL, image) == 37)
        assert dual_die.post_owner.get() is None
        assert torch.all(wave.decode(pipeline, None, dict(FULL, width=2048), image) == 0)
        os.environ["H3_VAE_POST"] = "0"
        assert torch.all(wave.decode(pipeline, None, FULL, image) == 0)
        assert dual_die.post_owner.get() is None


def paired(source, load_model, ops, rank, device):
    from test_r49d_vae_ascendc import check_isolation, observe_capture

    assert ops.use_fa261 and ops.cubes in (20, 24)
    dual_die.wave_p2p.set(True)
    torch.manual_seed(49)
    torch.npu.manual_seed(49)
    z = torch.randn(1, 24, 1, 256, 256, device=device)
    image = SimpleNamespace(minimax_h3_quantize_image=lambda x: (x * 255).clamp(0, 255).to(torch.uint8))
    with observe_capture() as captures:
        vae = load_model()
        fusion.install_vae_fusion(vae)
        try:
            x = vae.decode_latent(z, group=dist.group.WORLD)
            assert not rank and x.dtype == torch.float32 and x.shape == (1, 3, 4096, 4096)
            assert torch.isfinite(x).all().item()
            del x
        except dual_die.TilesSent:
            assert rank == 1
        assert captures == [0]

    def log(*args):
        if not rank:
            print(*args, flush=True)

    pipeline = SimpleNamespace(vae=vae, _vae_group=dist.group.WORLD, _vae_cuda_graph=False)

    def decode(model):
        assert model is pipeline.vae
        return wave.decode(pipeline, z, FULL, image)

    def compare():
        if rank:
            return
        a, b = results.values()
        assert a.shape == b.shape == (1, 4096, 4096, 3)
        assert a.dtype == b.dtype == torch.uint8 and b.is_contiguous()
        equal = torch.equal(a, b)
        log("RGB_bit_exact", equal, "NaN=0 Inf=0")
        assert equal, ("RGB_diff_bytes", (a != b).sum().item())

    names = ("18eb4a2", "M49o")
    results = {}
    times = {name: [] for name in names}
    pack = fusion._pack_stitch_tiles

    def checked_pack(tiles):
        packed = pack(tiles)
        assert packed.is_contiguous() and packed.data_ptr() == tiles[0].data_ptr()
        assert torch.isfinite(packed).all().item()
        log("packed441_zero_copy=True")
        return packed

    # Use the real image_wave.decode and stop the clock at the HWC tensor.
    # The latent is already unpatched. Pinned D2H is measured separately.
    with patch.object(wave, "_latent", return_value=z), \
            patch.object(wave, "_copy_hwc", lambda rgb, *args: rgb), \
            patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        try:
            os.environ["H3_VAE_POST"] = "0"
            results[names[0]] = decode(vae)
            os.environ["H3_VAE_POST"] = "1"
            with patch.object(fusion, "_pack_stitch_tiles", side_effect=checked_pack), \
                    patch.object(fusion, "_stitch_rgb", wraps=fusion._stitch_rgb) as rgb:
                results[names[1]] = decode(vae)
                assert rgb.call_count == 1 - rank
            del rgb
            compare()
            check_isolation(source, decode, vae, rank, log)
            for i in range(14):
                for name in names[::1 if i % 2 == 0 else -1]:
                    os.environ["H3_VAE_POST"] = str(int(name == names[1]))
                    torch.npu.synchronize()
                    dist.barrier()
                    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                    start.record()
                    results[name] = decode(vae)
                    end.record()
                    end.synchronize()
                    if i >= 2:
                        times[name].append(start.elapsed_time(end))
                compare()
            assert formal.call_count == 0
        finally:
            print("rank", rank, "formal_captures", formal.call_count, flush=True)
    both = [None, None]
    dist.all_gather_object(both, times)
    if not rank:
        a, b = [statistics.median(map(max, zip(both[0][name], both[1][name]))) for name in names]
        log("TIMES", both)
        log("AIC", ops.cubes, names[0], a, names[1], b, "delta_ms", b-a, f"m49o_ms={b:.9f}")


if __name__ == "__main__":
    import test_m45_vae_w2_resscale as runner
    runner.paired = paired
    runner.run(int(sys.argv[1]))
