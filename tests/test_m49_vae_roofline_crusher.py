"""M49 BF16 weight round trips and paired 441-tile TP2 graph replays."""
import copy
import math
import os
import statistics
import sys
from unittest.mock import patch

import torch

import test_m45_vae_w2_resscale as runner
from test_r49d_vae_ascendc import check_isolation, observe_capture


def test_m49_nz_roundtrip():
    from catlass_fc1 import pack_nz, unpack_nz
    from vae_ascendc import pack_qkv, pack_w1, unpack_w1

    for n, k in ((3072, 1024), (1024, 1024), (8192, 1024), (1024, 4096)):
        w = torch.randn(n, k, dtype=torch.bfloat16)
        b = torch.randn(n, dtype=w.dtype)
        if n == 8192:
            restored, bias = unpack_w1(*pack_w1(w, b))
        elif n == 3072:
            weight, bias = pack_qkv(w, b)
            restored = unpack_nz(weight).view(3, 16, 64, k).transpose(0, 1).reshape(n, k)
            bias = bias.view(3, 16, 64).transpose(0, 1).reshape(n).bfloat16()
        else:
            restored, bias = unpack_nz(pack_nz(w)), b
        assert torch.equal(restored.view(torch.int16), w.view(torch.int16))
        assert torch.equal(bias.view(torch.int16), b.view(torch.int16))


def paired(source, load_model, ops, rank, device):
    import dual_die
    import torch.distributed as dist
    import vae_ascendc as ext
    import vae_fusion as fusion

    dual_die.wave_p2p.set(True)
    z = torch.randn(1, 24, 1, 256, 256, device=device)

    def log(*args):
        if not rank:
            print(*args, flush=True)

    def decode(model):
        try:
            return model.decode_latent(z, group=dist.group.WORLD)
        except dual_die.TilesSent:
            assert rank == 1

    with patch.dict(os.environ, H3_VAE_FUSION="0", H3_VAE_SPLIT_LINEAR="0", H3_VAE_GRAPH="0"):
        native = load_model()
        eager = decode(native)
        torch.npu.synchronize()
        del native
    dist.barrier()

    def compare(reference, rgb):
        if rank:
            return
        assert rgb.shape == reference.shape == eager.shape == (1, 3, 4096, 4096)
        assert all(torch.isfinite(t).all() for t in (eager, reference, rgb))

        def psnr(ref):
            mse = float((ref.float() - rgb.float()).square().mean())
            return -10 * math.log10(mse) if mse else math.inf

        a, b = psnr(eager), psnr(reference)
        log("PSNR_eager", a, "PSNR_R53", b, "NaN=0 Inf=0")
        assert a >= 55.0 and b >= 56.0, (a, b)

    models, results = {}, {}
    for name in ("R53", "M49"):
        impl = copy.copy(ops)
        impl._logged_proj = set()
        if name == "R53":
            impl.tuned = False
        assert impl.tuned == (name == "M49")
        model = load_model()
        before = torch.npu.memory_allocated()
        widths = []
        launch = impl.proj_scale

        def trace(a, *args):
            widths.append(tuple(a.shape))
            return launch(a, *args)

        with (patch.object(ext, "current_ops", return_value=impl), observe_capture() as counts,
              patch.object(impl, "proj_scale", trace)):
            fusion.install_vae_fusion(model)
            results[name] = decode(model)
        torch.npu.synchronize()
        out_shape = (32, 16, 261, 64) if impl.tuned else (32, 261, 1024)
        assert widths == [out_shape, (32, 261, 4096)] * 48, widths[:4]
        models[name] = model
        log(name, "dummy_nonzeros", counts, "input_shape", out_shape,
            "allocated_delta", torch.npu.memory_allocated() - before)
    compare(results["R53"], results["M49"])
    times = {name: [] for name in models}
    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        check_isolation(source, decode, models["M49"], rank, log)
        for i in range(10):
            for name in (("M49", "R53") if i % 2 else ("R53", "M49")):
                torch.npu.synchronize()
                dist.barrier()
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                results[name] = decode(models[name])
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end))
            compare(results["R53"], results["M49"])
        assert formal.call_count == 0
        log("formal_captures", formal.call_count)
    both = [None, None]
    dist.all_gather_object(both, times)
    if rank == 0:
        a, b = [statistics.median(map(max, zip(both[0][name], both[1][name]))) for name in models]
        log("TIMES", both)
        log("AIC", ops.cubes, "R53", a, "M49", b, "delta_ms", b - a, f"m49_vae_ms={b:.9f}")


if __name__ == "__main__":
    runner.paired = paired
    runner.run(int(sys.argv[1]))
