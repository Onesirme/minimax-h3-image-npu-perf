"""M45 full-tile projection tests and alternating two-rank 4K VAE timings."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import vae_ascendc as ext
import vae_fusion as fusion


def test_projection_layout():
    from catlass_fc1 import pack_nz, unpack_nz
    for k in (1024, 4096):
        w = torch.randn(1024, k, dtype=torch.bfloat16)
        restored = unpack_nz(pack_nz(w))
        assert torch.equal(w.view(torch.int16), restored.view(torch.int16))


def log(*args):
    print(*args, flush=True)


def micro(model, ops, device):
    import torch_npu
    from catlass_fc1 import pack_nz, unpack_nz
    from test_m42_vae_w1_swiglu import capture

    blocks = model.decoder.transformer_blocks
    block = blocks[0]
    projections = []
    for name, layer, scale in (("OUT", block.attn.to_out, block.scale1),
                               ("W2", block.ff.w2, block.scale2)):
        w, b = layer.weight, layer.bias
        packed = pack_nz(w.contiguous()), b.float().contiguous()
        assert torch.equal(unpack_nz(packed[0]).cpu().view(torch.int16), w.cpu().view(torch.int16))
        assert torch.equal(packed[1].bfloat16().cpu().view(torch.int16), b.cpu().view(torch.int16))
        layer.weight.data = torch_npu.npu_format_cast(w, 29)
        projections.append((name, layer, packed, scale))
        log(name, "NZ roundtrip 0 ULP")

    def probe(name, fn, args, ref):
        graph, static, (out,) = capture(fn, args)
        assert out.shape == ref.shape and out.dtype == ref.dtype == torch.bfloat16
        assert torch.isfinite(out).all() and torch.isfinite(ref).all()
        error = out.float() - ref.float()
        noise = float(error.square().sum())
        snr = 10 * math.log10(float(ref.float().square().sum()) / noise) if noise else math.inf
        log(name, "max_abs", float(error.abs().max()), "SNR_dB", snr, "NaN=0 Inf=0")
        with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
            samples = []
            for _ in range(9):
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(16):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / 16)
            before = out.clone()
            for t in static:
                t[0].neg_()
            graph.replay()
            diff = (out.view(torch.int16) != before.view(torch.int16)).flatten(1).sum(1)
            assert int(diff[0]) > 0 and int(diff.sum()) == int(diff[0]), (name, diff)
            for t in static:
                t.bernoulli_(0.5).mul_(60).sub_(30)
            graph.replay()
            nan, inf = int(torch.isnan(out).sum()), int(torch.isinf(out).sum())
            log(name, "stress=+/-30 NaN", nan, "Inf", inf, "other_diff_bits=0",
                "dummy_nonzeros=0 formal_captures", formal.call_count)
            assert nan == inf == formal.call_count == 0, (name, nan, inf)
        ms = statistics.median(samples[2:])
        log(name, f"ms_per_call={ms:.9f}")
        return ms

    for seq in (261, 256):
        for batch in (1, 8, 16, 32):
            log("B", batch, "S", seq)
            x = torch.randn(batch, seq, 1024, device=device, dtype=torch.bfloat16)
            times = []
            for name, layer, packed, scale in projections:
                a = torch.randn(batch, seq, layer.in_features, device=device, dtype=x.dtype)
                ref, _ = ops.residual_rms(x, layer(a), scale, block.norm2.weight)
                times.append(probe(name, lambda v, r: (ops.proj_scale(v, *packed, r, scale),),
                                   (a, x), ref))
            w = block.norm2.weight
            _, ref = ops.residual_rms(x, torch.zeros_like(x), block.scale1, w)
            rms = probe("RMS", lambda r: (ops.rms_only(r, w),), (x,), ref)
            if (batch, seq) == (32, 261):
                total = 7 * (len(blocks) * sum(times) + (2 * len(blocks) - 1) * rms)
                log(f"m45b_micro_ms={total:.6f}")


def paired(source, load_model, ops, rank, device):
    import dual_die
    import torch.distributed as dist
    from test_r49d_vae_ascendc import observe_capture, check_isolation

    dual_die.wave_p2p.set(True)
    z = torch.randn(1, 24, 1, 256, 256, device=device)

    def decode(model):
        try:
            return model.decode_latent(z, group=dist.group.WORLD)
        except dual_die.TilesSent:
            assert rank == 1

    def warm(name, out, w2):
        impl = copy.copy(ops)
        impl.use_out, impl.use_w2 = out, w2
        model = load_model()
        with (patch.object(ext, "current_ops", return_value=impl), observe_capture() as counts,
              patch.object(impl, "proj_scale", wraps=impl.proj_scale) as proj,
              patch.object(impl, "rms_only", wraps=impl.rms_only) as rms):
            fusion.install_vae_fusion(model)
            rgb = decode(model)
            n = 2 * len(model.decoder.transformer_blocks)
            widths = [call.args[0].size(-1) for call in proj.call_args_list]
            actual = widths.count(1024), widths.count(4096), rms.call_count
            log(name, "dummy_nonzeros", counts, "calls OUT W2 RMS", actual)
            assert counts == [0] and actual == (n * out, n * w2, n * out + (n - 2) * w2)
        return model, rgb

    def compare(name, reference, rgb):
        if rank:
            return
        assert rgb.shape == reference.shape == eager.shape == (1, 3, 4096, 4096)
        assert torch.isfinite(rgb).all()

        def psnr(ref):
            mse = float((ref.float() - rgb.float()).square().mean())
            return -10 * math.log10(mse) if mse else math.inf

        eager_db, r52_db = psnr(eager), psnr(reference)
        log(name, "RGB_PSNR_eager_dB", eager_db, "RGB_PSNR_R52_dB", r52_db, "NaN=0 Inf=0")
        assert eager_db >= 55.0 and r52_db >= 56.0, (name, eager_db, r52_db)

    with patch.dict(os.environ, H3_VAE_FUSION="0", H3_VAE_SPLIT_LINEAR="0", H3_VAE_GRAPH="0"):
        native = load_model()
        assert not getattr(native.decoder, "_h3_vae_fusion", False)
        eager = decode(native)
        torch.npu.synchronize()
        if rank == 0:
            assert torch.isfinite(eager).all()
        del native
    dist.barrier()
    assert ops.use_qkv and ops.use_w1
    variants = {"R52": (False, False), "OUT": (True, False), "W2": (False, True), "M45": (True, True)}
    models, results = {}, {}
    for name, flags in variants.items():
        models[name], results[name] = warm(name, *flags)
        compare(name, results["R52"], results[name])

    times = {name: [] for name in variants}
    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        for name in ("OUT", "W2", "M45"):
            log("isolation", name)
            check_isolation(source, decode, models[name], rank, log)
        names = list(variants)
        for i in range(len(names)):
            order = names[i:] + names[:i]
            for sequence in (order, order[::-1]):
                for name in sequence:
                    torch.npu.synchronize()
                    dist.barrier()
                    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    results[name] = decode(models[name])
                    end.record()
                    end.synchronize()
                    times[name].append(start.elapsed_time(end))
                for name in names[1:]:
                    compare(name, results["R52"], results[name])
        log("formal_captures", formal.call_count, "samples_ms", times)
        assert formal.call_count == 0
    both = [None, None]
    dist.all_gather_object(both, times)
    if rank == 0:
        medians = {name: statistics.median(map(max, zip(both[0][name], both[1][name]))) for name in names}
        for name, elapsed in medians.items():
            log(name, f"ms={elapsed:.6f} delta_vs_R52={elapsed-medians['R52']:.6f}")
        log(f"m45b_vae_ms={medians['M45']:.6f}")


@torch.inference_mode()
def run(cube, standalone=False):
    import torch_npu
    import torch.distributed as dist
    import dual_die
    import h3_a3

    rank = int(os.getenv("LOCAL_RANK", "0"))
    device = f"npu:{rank}"
    torch.npu.set_device(rank)
    torch_npu.npu.set_device_limit(rank, cube, cube * 2)
    limits = torch_npu.npu.get_device_limit(rank)
    assert limits["cube_core_num"] == cube and limits["vector_core_num"] == 2 * cube
    torch.npu.config.allow_internal_format = True
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.manual_seed(49)
    torch.npu.manual_seed(49)
    torch.npu.reset_peak_memory_stats()

    ops = ext.current_ops()
    assert ops is not None and ops.cores == cube * 2 and ops.cubes == cube
    log(limits, "rank", rank, "launch_aiv", ops.cores)
    root = Path(os.environ["OMNI_SOURCE"])
    path = root / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"
    spec = importlib.util.spec_from_file_location("upstream", path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    source._run_tiles = dual_die.tp2_tiles(source, 32, 8)
    source._assemble_tiles = h3_a3.row_assembler(source._assemble_tiles, source._blend)

    def load_model():
        m = source.MiniMaxH3ImageVAE.from_pretrained("/workspace/MiniMax-H3-Image/vae")
        del m.encoder
        m.to(device)
        m.prepare_decoder_weights()
        return m

    if standalone:
        micro(load_model(), ops, device)
        log("rank", rank, "HBM_peak_allocated_bytes", torch.npu.max_memory_allocated(),
            "HBM_peak_reserved_bytes", torch.npu.max_memory_reserved())
        return
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 2
    try:
        paired(source, load_model, ops, rank, device)
    finally:
        log("rank", rank, "HBM_peak_allocated_bytes", torch.npu.max_memory_allocated(),
            "HBM_peak_reserved_bytes", torch.npu.max_memory_reserved())
        dist.destroy_process_group()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:] == ["micro"])
