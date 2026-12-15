"""CPU regressions and two-rank NPU ABBA for the 441-tile VAE."""
import math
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
import vae_fusion as fusion
import vae_split

MINIMAX_H3_IMAGE_VAE_RATIO = 16


def _corner_pixels(image):
    # Each of the 20 x 20 intersections starts at a 192-pixel stride.
    return image[..., 192:4032, 192:4032].unfold(-2, 64, 192).unfold(-2, 64, 192)


def test_corner_pixels():
    image = torch.arange(4096 * 4096, dtype=torch.int32).reshape(4096, 4096)
    corners = _corner_pixels(image)
    assert corners.shape == (20, 20, 64, 64)
    for r in range(20):
        for c in range(20):
            y, x = 192 * (r + 1), 192 * (c + 1)
            assert torch.equal(corners[r, c], image[y:y + 64, x:x + 64])


def _check_stitch_corners(assemble, rows, stitched, log):
    # Compare the identical decoded tiles, before the RGB postprocessing.
    reference = assemble(rows, [64] * 20, [64] * 20)
    actual = _corner_pixels(stitched.cpu())
    expected = _corner_pixels(reference.cpu())
    assert actual.shape == expected.shape == (1, 3, 1, 20, 20, 64, 64)
    delta = actual - expected
    maximum = delta.abs().max().item()
    mse = delta.square().mean().item()
    psnr = -10 * math.log10(mse) if mse else math.inf
    exact = torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    log("corners=400", "max_abs", maximum, "PSNR", psnr, "bit_exact", exact)
    assert exact or (maximum <= 1e-5 and psnr >= 100), (maximum, psnr, exact)


def test_stitch_grid_isolation():
    class NPUView(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    latent = torch.arange(24 * 256 * 256, dtype=torch.float32).view(1, 24, 1, 256, 256)
    tiles = list(fusion._stitch_tile_grid(latent))
    assert len(tiles) == 441
    assert all(t.is_contiguous() for t in tiles)
    views = [t.as_subclass(NPUView) for t in tiles]
    assert vae_split._tile_grid(views)
    views[1], views[2] = views[2], views[1]
    assert not vae_split._tile_grid(views)
    before = latent.clone()
    tiles[10].mul_(10)
    assert torch.equal(latent, before)
    for i, tile in enumerate(tiles):
        y, x = (i // 21) * 12, (i % 21) * 12
        ref = before[..., y:y + 16, x:x + 16]
        assert torch.equal(tile, ref * 10 if i == 10 else ref)


def test_pack_stitch_tiles():
    # Real storage pointers, no pixel allocation or initialization on the NPU.
    packed = torch.empty((441, 1, 3, 1, 256, 256))
    tiles = list(packed.unbind(0))
    with patch.object(torch, "stack", side_effect=AssertionError("unnecessary stack")):
        view = fusion._pack_stitch_tiles(tiles)
        assert view.data_ptr() == packed.data_ptr() and view.stride() == packed.stride()
    with patch.object(torch, "stack") as stack:
        tiles[2], tiles[3] = tiles[3], tiles[2]
        assert fusion._pack_stitch_tiles(tiles) is stack.return_value
        tiles[2], tiles[3] = tiles[3], tiles[2]
        tiles[1] = torch.empty_like(tiles[1])
        assert fusion._pack_stitch_tiles(tiles) is stack.return_value
        assert stack.call_count == 2


def test_stitch_toggle_and_fallback():
    class MiniMaxH3ImageVAE:
        decoder = SimpleNamespace(_h3_stitch_ops=object())

        def _tiled(self, x, fn, *, latent_in, group=None):
            return x, fn, latent_in, group

    with patch.dict(os.environ, H3_VAE_STITCH="0"):
        vae = MiniMaxH3ImageVAE()
        fusion._install_stitch(vae)
        assert "_tiled" not in vars(vae)
    with patch.dict(os.environ), torch.inference_mode():
        os.environ.pop("H3_VAE_STITCH", None)
        fusion._install_stitch(vae)
        assert "_tiled" in vars(vae)
        x = torch.empty(1, 24, 1, 128, 256)
        assert vae._tiled(x, None, latent_in=True, group=3) == (x, None, True, 3)


def test_stitch_launch_and_weights():
    tiles = torch.empty(441, 1, 3, 1, 256, 256).unbind(0)
    for cores in (40, 48):
        def launch(n, tensors):
            packed, weights, image = tensors
            assert n == cores and packed.data_ptr() == tiles[0].data_ptr()
            assert image.shape == (1, 3, 1, 4096, 4096)
            assert weights is fusion._stitch_weights(packed.device, packed.dtype)
            ramp = torch.arange(64) / 64
            assert torch.equal(weights, torch.cat((1 - ramp, ramp)))
            image.flatten()[0] = n

        ops = SimpleNamespace(cores=cores, lib=SimpleNamespace(queued_stitch=launch))
        assert fusion._stitch441(ops, tiles).flatten()[0] == cores


def paired(source, load_model, ops, rank, device):
    from test_r49d_vae_ascendc import check_isolation, observe_capture
    assert ops.use_fa261 and ops.cubes in (20, 24) and ops.cores == 2 * ops.cubes
    dual_die.wave_p2p.set(True)
    torch.manual_seed(49)
    torch.npu.manual_seed(49)
    z = torch.randn(1, 24, 1, 256, 256, device=device)
    def log(*args):
        if rank == 0:
            print(*args, flush=True)
    def decode(model):
        try:
            return model.decode_latent(z, group=dist.group.WORLD)
        except dual_die.TilesSent:
            assert rank == 1
    models, results = {}, {}
    for name, flag in (("4ec9d76", "0"), ("M49n", "1")):
        with patch.dict(os.environ, H3_VAE_STITCH=flag), observe_capture() as counts:
            model = load_model()
            fusion.install_vae_fusion(model)
            assert ("_tiled" in model.__dict__) == (flag == "1")
            decode(model)
            torch.npu.synchronize()
            assert model.decoder._h3_stitch_ops.use_fa261 and counts == [0]
            models[name] = model
        log(name, "dummy_nonzeros", counts, "H3_VAE_FA261", model.decoder._h3_stitch_ops.use_fa261)
    def compare():
        if rank:
            return
        a, b = results["4ec9d76"], results["M49n"]
        assert a.shape == b.shape == (1, 3, 4096, 4096)
        a, b = [v.cpu().contiguous() for v in (a, b)]
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        mse = (a.float() - b.float()).square().mean().item()
        psnr = -10 * math.log10(mse) if mse else math.inf
        exact = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        log("PSNR_4ec9d76", psnr, "RGB_bit_exact", exact, "NaN=0 Inf=0")
        assert exact and psnr == math.inf, (psnr, exact)
    times = {k: [] for k in models}
    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        try:
            with patch.object(fusion, "_stitch441", wraps=fusion._stitch441) as stitch, \
                    patch.object(fusion, "_stitch_tile_grid", wraps=fusion._stitch_tile_grid) as grid:
                for name in models:
                    results[name] = decode(models[name])
                    torch.npu.synchronize()
                log("queued_stitch calls", stitch.call_count)
                assert stitch.call_count == 1 - rank and grid.call_count == 1
            if rank == 0:
                latent = grid.call_args.args[0]
                packed = torch.cat(fusion._stitch_tile_grid(latent)).cpu()
                raw = latent.cpu()
                native = torch.cat([raw[..., y:y + 16, x:x + 16]
                                    for y in range(0, 241, 12) for x in range(0, 241, 12)])
                same = torch.equal(packed.view(torch.uint8), native.view(torch.uint8))
                log("packed_grid_bit_exact", same)
                assert same
                del latent, packed, raw, native
            del grid
            if rank == 0:
                with torch.inference_mode():
                    tiles = stitch.call_args.args[1]
                    log("output_storages", len({t.untyped_storage().data_ptr() for t in tiles}),
                        "first_stride_bytes", tiles[1].data_ptr() - tiles[0].data_ptr())
                    rows = [tiles[i:i + 21] for i in range(0, 441, 21)]
                    samples = {"baseline": [], "stitch": [], "stack": []}
                    paths = {"baseline": lambda: source._assemble_tiles(rows, [64]*20, [64]*20),
                             "stitch": lambda: fusion._stitch441(ops, tiles),
                             "stack": lambda: torch.stack(tiles)}
                    for i in range(14):
                        for key in (list(paths) if i % 2 == 0 else list(paths)[::-1]):
                            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                            start.record()
                            value = paths[key]()
                            end.record()
                            end.synchronize()
                            if i >= 2:
                                samples[key].append(start.elapsed_time(end))
                            del value
                    log("BLEND_MS", {k: statistics.median(v) for k, v in samples.items()})
                    _check_stitch_corners(source._assemble_tiles.__wrapped__, rows, paths["stitch"](), log)
                    del tiles, rows, paths
            del stitch
            compare()
            dist.barrier()
            check_isolation(source, decode, models["M49n"], rank, log)
            for i in range(14):
                for name in (list(models) if i % 2 == 0 else list(models)[::-1]):
                    torch.npu.synchronize()
                    dist.barrier()
                    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    results[name] = decode(models[name])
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
    if rank == 0:
        a, b = [statistics.median(map(max, zip(both[0][name], both[1][name]))) for name in models]
        log("TIMES", both)
        log("AIC", ops.cubes, "4ec9d76", a, "M49n", b, "delta_ms", b-a, f"m49n_vae_ms={b:.9f}")


if __name__ == "__main__":
    import test_m45_vae_w2_resscale as runner
    runner.paired = paired
    runner.run(int(sys.argv[1]))
