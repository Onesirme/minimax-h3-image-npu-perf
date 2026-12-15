"""M49h standalone NPUGraph attention parity, isolation and paired timings."""
import math
import statistics
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_m42_vae_w1_swiglu import capture
import vae_ascendc as ext


def reference(q, k, v):
    a, b, c = (x.cpu().float() for x in (q, k, v))
    scores = torch.matmul(a, b.transpose(-1, -2)) * 0.125
    return torch.matmul(scores.softmax(dim=-1), c)


def psnr(ref, actual):
    mse = (ref - actual.cpu().float()).square().mean().item()
    peak = ref.abs().max().item()
    return 10.0 * math.log10(peak * peak / mse) if mse else math.inf


def test_reference():
    for s in (256, 261):
        q = torch.zeros(1, 1, s, 64)
        v = torch.arange(s, dtype=torch.float32).view(1, 1, s, 1).expand_as(q)
        torch.testing.assert_close(reference(q, q, v), v.mean(dim=-2, keepdim=True).expand_as(q))


def test_fa_switch(monkeypatch):
    monkeypatch.delenv("H3_VAE_FA261", raising=False)
    assert ext.VaeOps(None, 40).use_fa261
    monkeypatch.setenv("H3_VAE_FA261", "1")
    assert ext.VaeOps(None, 40).use_fa261
    monkeypatch.setenv("H3_VAE_FA261", "0")
    assert not ext.VaeOps(None, 40).use_fa261


def test_fa_workspace():
    from unittest.mock import Mock
    for cores in (40, 48):
        ops = ext.VaeOps(Mock(), cores)
        for s in (256, 261):
            q = torch.empty(8, 16, s, 64, dtype=torch.bfloat16)
            out = ops.fa261(q, q, q)
            cubes, tensors = ops.lib.queued_fa261.call_args.args
            assert cubes == cores // 2
            assert out.shape == q.shape and out.dtype == q.dtype
            assert tensors[-1].dtype == torch.float16
            pad = (s + 15) // 16 * 16
            assert tensors[-1].numel() == cubes * 3 * (2 * pad * pad + s * 64)


def paired(a, b):
    times = [[], []]
    for i in range(12):
        for index in ((0, 1) if i % 2 else (1, 0)):
            g = (a, b)[index]
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(16):
                g.replay()
            end.record()
            end.synchronize()
            if i >= 2:
                times[index].append(start.elapsed_time(end) / 16)
    return [statistics.median(t) for t in times]


def probe(ops, batch, seq):
    shape = (batch, 16, seq, 64)
    inputs = tuple(torch.randn(shape, dtype=torch.bfloat16, device="npu") for _ in range(3))
    sdpa, sdpa_inputs, (baseline,) = capture(lambda *args: (F.scaled_dot_product_attention(*args),), inputs)
    fa, static, (out,) = capture(lambda *args: (ops.fa261(*args),), inputs)
    assert out.shape == baseline.shape == shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    ref = reference(*inputs)
    assert torch.isfinite(ref).all()
    original = out.cpu()
    nan, inf = int(original.isnan().sum()), int(original.isinf().sum())
    db = psnr(ref, original)
    sdpa_db = psnr(ref, baseline)
    print("VERIFY", ops.cubes, batch, seq, "PSNR_FP32_dB", db, "SDPA_dB", sdpa_db,
          "NaN", nan, "Inf", inf, "max_abs", (ref-original.float()).abs().max().item(), flush=True)
    assert nan == inf == 0 and db >= sdpa_db - 0.1 and db >= 69.0, (
        ops.cubes, batch, seq, db, sdpa_db, nan, inf)

    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        target = min(1, batch - 1)
        for t in static:
            t[target].neg_()
        fa.replay()
        changed = out.cpu().view(torch.int16) != original.view(torch.int16)
        diff = int(changed[:target].sum() + changed[target + 1:].sum())
        print("ISOLATION", ops.cubes, batch, seq, "other_items_diff_bits", diff, flush=True)
        assert changed[target].any() and diff == 0
        for t, src in zip(static, inputs, strict=True):
            t.copy_(src)
        fa.replay()
        assert torch.equal(out.cpu().view(torch.int16), original.view(torch.int16))
        base, trial = paired(sdpa, fa)
        assert formal.call_count == 0
        assert torch.equal(out.cpu().view(torch.int16), original.view(torch.int16))
    print("PAIR", ops.cubes, batch, seq, "SDPA_ms", base, "FA_ms", trial, "SDPA_168_ms", base*168,
          "FA_168_ms", trial*168, "delta_168_ms", (trial-base)*168,
          "dummy_nonzeros=0 formal_captures=0", flush=True)
    if (batch, seq) == (32, 261):
        print(f"m49h_fa_ms={trial*168:.9f}", flush=True)


@torch.inference_mode()
def standalone(cubes):
    import torch_npu

    torch.npu.set_device(0)
    torch_npu.npu.set_device_limit(0, cubes, cubes * 2)
    torch.npu.config.allow_internal_format = True
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(49)
    torch.npu.manual_seed(49)
    torch.npu.reset_peak_memory_stats()
    ops = ext.current_ops()
    assert ops is not None and (ops.cubes, ops.cores) == (cubes, 2*cubes)
    print("LIMIT", torch.npu.get_device_limit(0), "AIC", ops.cubes, "AIV", ops.cores, flush=True)
    try:
        for seq in (261, 256):
            for batch in (32, 1, 2, 3, 8, 28, 29):
                probe(ops, batch, seq)
    finally:
        print("HBM", cubes, torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved(), flush=True)


def shootout(source, load_model, ops, rank, device):
    import os

    import dual_die
    from test_r49d_vae_ascendc import check_isolation, observe_capture
    import torch.distributed as dist
    import vae_fusion as fusion

    dual_die.wave_p2p.set(True)
    torch.manual_seed(49)
    torch.npu.manual_seed(49)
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
        assert a >= 53.0 and b >= 53.0, (a, b)

    models, results = {}, {}
    for name in ("R53", "M49", "M49h"):
        with patch.dict(os.environ, H3_VAE_FA261="1" if name == "M49h" else "0"):
            impl = ext.VaeOps(ops.lib, ops.cores)
        impl.cubes = ops.cubes
        assert impl.use_fa261 == (name == "M49h")
        if name == "R53":
            impl.tuned = False
        assert impl.tuned == (name != "R53")
        model = load_model()
        before = torch.npu.memory_allocated()
        heads = []
        launch = impl.fa261

        def trace(q, k, v):
            out = launch(q, k, v)
            if not heads:
                # Real warmup tiles only. The later graph capture uses dummy inputs.
                ref = reference(q, k, v)
                sdpa = F.scaled_dot_product_attention(q, k, v)
                fa_db, sdpa_db = psnr(ref, out), psnr(ref, sdpa)
                print("FIRST rank", rank, "fa261_first_layer_fp32_psnr", fa_db,
                      "sdpa_first_layer_fp32_psnr", sdpa_db, flush=True)
                assert fa_db >= sdpa_db, (rank, fa_db, sdpa_db)
            heads.append(tuple(q.shape))
            return out

        with (patch.object(ext, "current_ops", return_value=impl), observe_capture() as counts,
              patch.object(impl, "fa261", trace)):
            fusion.install_vae_fusion(model)
            results[name] = decode(model)
        torch.npu.synchronize()
        assert heads == [(32, 16, 261, 64)] * (48 if impl.use_fa261 else 0), (name, len(heads))
        assert counts == [0], counts
        models[name] = model
        log(name, "dummy_nonzeros", counts, "warm_capture_fa", len(heads),
            "allocated_delta", torch.npu.memory_allocated() - before)
    compare(results["R53"], results["M49h"])
    times = {name: [] for name in ('M49', 'M49h')}
    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        check_isolation(source, decode, models["M49h"], rank, log)
        # Two warmup pairs, followed by twelve alternating timed pairs.
        for i in range(14):
            for name in (("M49", "M49h") if i % 2 == 0 else ("M49h", "M49")):
                torch.npu.synchronize()
                dist.barrier()
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                results[name] = decode(models[name])
                end.record()
                end.synchronize()
                if i >= 2:
                    times[name].append(start.elapsed_time(end))
            compare(results["R53"], results["M49h"])
        assert formal.call_count == 0
        log("formal_captures", formal.call_count)
    both = [None, None]
    dist.all_gather_object(both, times)
    if rank == 0:
        b, c = [statistics.median(map(max, zip(both[0][name], both[1][name]))) for name in times]
        assert all(len(t) == 12 for measurements in both for t in measurements.values())
        log("TIMES", both)
        log("AIC", ops.cubes, "M49", b, "M49h", c,
            "delta_M49_ms", c - b, f"m49h_vae_ms={c:.9f}")


if __name__ == "__main__":
    if "paired" in sys.argv:
        import test_m45_vae_w2_resscale as runner
        runner.paired = shootout
        runner.run(int(sys.argv[1]))
    else:
        standalone(int(sys.argv[1]))
