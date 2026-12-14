"""M42d VAE regression tests and paired graph checks against the R49d build."""
import importlib.util
import math
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import vae_ascendc as ext
import vae_fusion as fusion


def test_w1_layout():
    from catlass_fc1 import pack, pack_nz, unpack_nz
    w = torch.randn(8192, 1024, dtype=torch.bfloat16)
    b = torch.randn(8192, dtype=w.dtype)
    packed = ext.pack_w1(w, b)
    assert torch.equal(packed[0], pack(w))
    assert torch.equal(unpack_nz(pack_nz(w)), w)
    for ref, restored in zip((w, b), ext.unpack_w1(*packed), strict=True):
        assert torch.equal(ref.view(torch.int16), restored.view(torch.int16))


def unpack_qkv(packed):
    from catlass_fc1 import unpack_nz
    w = unpack_nz(packed[0]).view(3, 16, 64, 1024).transpose(0, 1).contiguous().view(3072, 1024)
    b = packed[1].bfloat16().view(3, 16, 64).transpose(0, 1).contiguous().view(3072)
    return w, b


def test_qkv_layout():
    w = torch.randn(3072, 1024, dtype=torch.bfloat16)
    b = torch.randn(3072, dtype=w.dtype)
    restored = unpack_qkv(ext.pack_qkv(w, b))
    assert all(torch.equal(a.view(torch.int16), z.view(torch.int16))
               for a, z in zip((w, b), restored, strict=True))


def test_clean_sources():
    for name in ("vae_ops.cpp", "vae_queue.cpp", "vae_w1_swiglu.cpp", "vae_ascendc.py",
                 "vae_fusion.py", "vae_build.sh", "vae_fused_gemm.cpp"):
        src = Path(ext.__file__).with_name(name).read_text()
        for token in (".op" + "_coord", ".record" + "_stream(", "pow" + "2"):
            assert token not in src
    print("CLEAN_ZERO_REFS")


def log(*args):
    print(*args, flush=True)


def baseline(cores):
    path = Path(os.environ["R49D_LIB"])
    spec = importlib.util.spec_from_file_location("_h3_vae_ext", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    ops = ext.VaeOps(lib, cores)
    ops.use_w1 = ops.use_qkv = False
    return ops


def capture(fn, args):
    static = tuple(torch.zeros_like(t) for t in args)
    fn(*static)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fn(*static)
    assert all(int(t.count_nonzero()) == 0 for t in static)
    for t, src in zip(static, args, strict=True):
        t.copy_(src)
    graph.replay()
    return graph, static, out


def probe(name, funcs, args, repeats):
    graphs = [capture(fn, args) for fn in funcs]
    for i, (a, b) in enumerate(zip(graphs[0][2], graphs[1][2], strict=True)):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
        nan = int(torch.isnan(b).sum())
        inf = int(torch.isinf(b).sum())
        assert torch.isfinite(a).all() and nan == inf == 0, (name, i, nan, inf)
        err = a.float() - b.float()
        noise = float(err.square().sum())
        snr = 10 * math.log10(float(a.float().square().sum()) / noise) if noise else math.inf
        peak = float(err.abs().max())
        log(name, i, "max_abs", peak, "SNR_dB", snr, "NaN", nan, "Inf", inf)
        if name.startswith("qkv"):
            assert snr >= 80.0 and peak <= 0.032 and nan == inf == 0, (name, i, snr, peak)
        else:
            assert peak == 0.0 and torch.equal(a.cpu().view(torch.int16), b.cpu().view(torch.int16)), (name, i, peak)
    times = [[], []]
    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        for turn in range(6 + 15):
            for j in ((0, 1) if turn % 2 == 0 else (1, 0)):
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(16):
                    graphs[j][0].replay()
                end.record()
                end.synchronize()
                if turn >= 6:
                    times[j].append(start.elapsed_time(end) * repeats / 16)
        graph, static, outputs = graphs[1]
        if args[0].size(0) > 1:
            before = [v.clone() for v in outputs]
            for x in static:
                x[1].neg_()
            graph.replay()
            for u, v in zip(before, outputs, strict=True):
                diff = (u.view(torch.int16) != v.view(torch.int16)).flatten(1).sum(1)
                assert int(diff[1]) > 0 and int(diff.sum() - diff[1]) == 0, (name, diff)
            log(name, "other_diff_bits=0")
        for x in static:
            x.bernoulli_(0.5).mul_(60).sub_(30)
        graph.replay()
        nan = sum(int(torch.isnan(v).sum()) for v in outputs)
        inf = sum(int(torch.isinf(v).sum()) for v in outputs)
        log(name, "stress=+/-30 NaN", nan, "Inf", inf)
        assert nan == inf == 0, (name, nan, inf)
    a, b = map(statistics.median, times)
    log(name, f"M42_ms={a:.6f} M42d_ms={b:.6f} saved_ms={a-b:.6f}",
        "dummy_nonzeros=0 formal_captures", formal.call_count)
    return a, b


def micro(model, ops, device):
    import torch_npu
    blocks = model.decoder.transformer_blocks
    block = blocks[0]
    qkv = block.attn.to_qkv
    packed = ext.pack_qkv(qkv.weight, qkv.bias)
    for ref, actual in zip((qkv.weight, qkv.bias), unpack_qkv(packed), strict=True):
        assert torch.equal(ref.cpu().view(torch.int16), actual.cpu().view(torch.int16))
    qkv.weight.data = torch_npu.npu_format_cast(qkv.weight, 29)
    log("NZ roundtrip 0 ULP", "eps", block.attn.norm_q.eps)
    n = 7 * len(blocks)
    w1 = ext.pack_w1(block.ff.w1.weight, block.ff.w1.bias)
    for seq in (261, 256):
        angle = torch.randn(1, seq, 1, 32, device=device)
        rope = angle.cos().bfloat16(), angle.sin().bfloat16()
        for batch in (1, 8, 16, 32):
            x = torch.randn(batch, seq, 1024, device=device, dtype=torch.bfloat16)
            log("B", batch, "S", seq)
            _, elapsed = probe("qkv", (
                lambda a: ops.pack(qkv(a).view(batch, seq, 16, 192), *rope),
                lambda a: ops.qkv_pack(a, *packed, *rope)), (x,), n)
            if (batch, seq) == (32, 261):
                log(f"m42d_micro_ms={elapsed:.6f}")
                for variant in (1, 2, 3):
                    probe(f"w1_{variant}", (lambda a: (ops.w1_swiglu(a, *w1),),
                          lambda a: (ops.w1_swiglu(a, *w1, variant),)), (x,), n)


def paired(source, load_model, old, ops, rank, device):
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

    def warm(impl):
        model = load_model()
        with (patch.object(ext, "current_ops", return_value=impl), observe_capture() as counts,
              patch.object(impl, "w1_swiglu", wraps=impl.w1_swiglu) as calls,
              patch.object(impl, "qkv_pack", wraps=impl.qkv_pack) as qkv):
            fusion.install_vae_fusion(model)
            out = decode(model)
            n = 2 * len(model.decoder.transformer_blocks)
            actual = (calls.call_count, qkv.call_count)
            log("dummy_nonzeros", counts, "calls W1 QKV", actual)
            assert counts == [0] and actual == (n * impl.use_w1, n * impl.use_qkv)
        return model, out

    def compare(name, rgb):
        if rank:
            return
        assert rgb.shape == (1, 3, 4096, 4096)
        assert torch.isfinite(rgb).all()

        def psnr(ref):
            mse = float((ref.float() - rgb.float()).square().mean())
            return -10 * math.log10(mse) if mse else math.inf

        eager_db, r49d_db = psnr(eager), psnr(reference)
        log(name, "RGB_PSNR_eager_dB", eager_db, "RGB_PSNR_R49d_dB", r49d_db, "NaN=0 Inf=0")
        if name not in ("R49d", "M42"):
            assert eager_db >= 55.0 and r49d_db >= 60., (name, eager_db, r49d_db)

    import copy
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 2
    with patch.dict(os.environ, H3_VAE_FUSION="0", H3_VAE_SPLIT_LINEAR="0", H3_VAE_GRAPH="0"):
        native = load_model()
        assert not getattr(native.decoder, "_h3_vae_fusion", False)
        eager = decode(native)
        torch.npu.synchronize()
        if rank == 0:
            assert torch.isfinite(eager).all()
        del native
    dist.barrier()
    m42 = copy.copy(ops)
    m42.use_qkv = False
    assert ops.use_qkv and ops.use_w1
    names, variants = ("R49d", "M42", "M42d"), (old, m42, ops)
    models, results = [], []
    for name, impl in zip(names, variants, strict=True):
        model, rgb = warm(impl)
        models.append(model)
        results.append(rgb)
        if name == "R49d":
            reference = rgb
        compare(name, rgb)
    times = [[] for _ in names]
    with patch.object(torch.npu, "graph", side_effect=AssertionError("formal capture")) as formal:
        for model in models[2:]:
            check_isolation(source, decode, model, rank, log)
        indices = tuple(range(len(names)))
        for start_idx in indices:
            order = indices[start_idx:] + indices[:start_idx]
            for sequence in (order, order[::-1]):
                for j in sequence:
                    torch.npu.synchronize()
                    dist.barrier()
                    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    results[j] = decode(models[j])
                    end.record()
                    end.synchronize()
                    times[j].append(start.elapsed_time(end))
                reference = results[0]
                for name, rgb in zip(names[1:], results[1:], strict=True):
                    compare(name, rgb)
        log("formal_captures", formal.call_count, "samples_ms", times)
    both = [None, None]
    dist.all_gather_object(both, times)
    if rank == 0:
        medians = [statistics.median(map(max, zip(u, v))) for u, v in zip(*both)]
        for name, elapsed in zip(names, medians, strict=True):
            log(name, f"ms={elapsed:.6f} saved_vs_M42={medians[1]-elapsed:.6f}")
        log(f"m42d_vae_ms={medians[-1]:.6f}")
    dist.barrier()
    dist.destroy_process_group()


@torch.inference_mode()
def run(mode, cube):
    import torch_npu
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
    log(limits, "acl_aiv", ops.lib.aiv(), "launch_aiv", ops.cores)
    import dual_die
    import h3_a3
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

    try:
        old = baseline(ops.cores)
        assert not hasattr(old.lib, "queued_w1")
        maps = Path("/proc/self/maps").read_text()
        assert "/vae_ops.so" in maps and "/vae_ops_m42.so" in maps
        if mode == "micro":
            micro(load_model(), ops, device)
        elif mode == "paired":
            log("mode", mode, "AIC", cube, "rank", rank)
            paired(source, load_model, old, ops, rank, device)
        else:
            raise ValueError(mode)
    finally:
        log("rank", rank, "HBM_peak_allocated_bytes", torch.npu.max_memory_allocated(),
            "HBM_peak_reserved_bytes", torch.npu.max_memory_reserved())


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
