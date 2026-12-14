"""CPU guards and two-rank NPU acceptance. Pass 24 or 20 to each worker."""
import importlib.util
import math
import os
from pathlib import Path
import statistics
import sys
from contextlib import contextmanager, nullcontext
from unittest.mock import Mock, patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
import vae_ascendc as ext
import vae_fusion as fusion


@pytest.mark.parametrize("hardware,limit", [(48, 48), (48, 40), (40, 40), (40, 48)])
def test_device_limit(monkeypatch, hardware, limit):
    lib = Mock()
    lib.aiv.return_value = hardware
    npu = Mock()
    npu.current_device.return_value = 1
    npu.get_device_limit.return_value = {"vector_core_num": limit}
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", Mock(npu=npu))
    monkeypatch.setattr(ext, "load", lambda: lib)
    ops = ext.current_ops()
    npu.get_device_limit.assert_called_once_with(1)
    x = torch.empty(1, 261, 16, 192, dtype=torch.bfloat16)
    table = torch.empty(1, 261, 1, 32, dtype=x.dtype)
    outputs = ops.pack(x, table, table)
    assert all(t.shape == (1, 16, 261, 64) and t.is_contiguous() for t in outputs)
    lib.queued_pack.assert_called_once_with(min(hardware, limit), (x, table, table, *outputs))
    x = torch.empty(7, 1024, dtype=x.dtype)
    w = x[0]
    outputs = ops.residual_rms(x, x, w, w)
    lib.queued_rms.assert_called_once_with(min(hardware, limit), (x, x, w, w, *outputs))


def test_unbuilt_extension(monkeypatch, tmp_path):
    monkeypatch.setattr(ext, "bundle", lambda: (tmp_path,))
    assert ext.current_ops() is None


def rgb_psnr(ref, actual):
    assert ref.shape == actual.shape == (1, 3, 4096, 4096)
    mse = (ref.float() - actual.float()).square().mean().item()
    assert math.isfinite(mse), mse
    psnr = -10 * math.log10(mse) if mse else math.inf
    assert psnr >= 55., psnr
    return psnr


@contextmanager
def observe_capture():
    make_decode, graph = fusion._graph_decode, torch.npu.graph
    inputs, counts = [], []
    recording = False

    def wrap(native):
        def observe(x):
            if recording:
                inputs.append(x)
            return native(x)
        return make_decode(observe)

    @contextmanager
    def capture(*args, **kwargs):
        nonlocal recording
        with graph(*args, **kwargs):
            recording = True
            try:
                yield
            finally:
                recording = False
        # The real input is copied only after the context exits.
        assert len(inputs) == 1
        counts.append(inputs.pop().count_nonzero().item())
        assert counts == [0], counts

    with patch.object(fusion, "_graph_decode", wrap), patch.object(torch.npu, "graph", capture):
        yield counts
    assert counts == [0]


def test_zero_capture_replay(monkeypatch):
    npu = Mock()
    npu.graph.return_value = nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)

    def native(x):
        out = x.square()
        npu.NPUGraph.return_value.replay.side_effect = lambda: out.copy_(x.square())
        return out

    x = torch.arange(32, dtype=torch.bfloat16).view(32, 1)
    with observe_capture():
        decode = fusion._graph_decode(native)
        decode(x)
        before = decode(x)
        x[10].mul_(10)
        after = decode(x)
        assert torch.equal(after, x.square())
        assert (after != before).flatten().nonzero().tolist() == [[10]]
    npu.NPUGraph.assert_called_once()


def check_outputs(name, ref, out, log):
    for i, (a, b) in enumerate(zip(ref, out, strict=True)):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
        assert b.is_contiguous()
        a, b = a.cpu(), b.cpu()
        bad = (~torch.isfinite(b)).sum().item()
        assert bad == 0 and torch.isfinite(a).all(), (name, i, bad)
        error = a.float() - b.float()
        peak = error.abs().max().item()
        noise = error.square().sum().item()
        snr = 10 * math.log10(a.float().square().sum().item() / noise) if noise else math.inf
        log(name, i, "max_diff", peak, "SNR_dB", snr, "NaN_Inf", bad)
        if name == "pack" and i < 2:
            def ordered(t):
                bits = t.view(torch.int16).int()
                return torch.where(bits < 0, -32768 - bits, bits)
            ulp = (ordered(a) - ordered(b)).abs().max().item()
            log(name, i, "max_ulp", ulp)
            assert ulp <= 1, ulp
        elif name == "pack" or i == 0:
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        else:
            assert peak <= 0.0078125 and snr >= 100., (peak, snr)


def probe_kernels(model, ops, device, log):
    def probe(name, fn, args, ref):
        static = [torch.zeros_like(t) for t in args]
        fn(*static)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = fn(*static)
        for t, src in zip(static, args):
            t.copy_(src)
        graph.replay()
        check_outputs(name, ref, actual, log)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(7 * 24):
            graph.replay()
        end.record()
        end.synchronize()
        log(name, "NPUGraph PASS 7x24_ms", start.elapsed_time(end))

    block, following = model.decoder.transformer_blocks[:2]
    x, delta = [torch.randn(32, 261, 1024, device=device, dtype=torch.bfloat16) for _ in range(2)]
    qkv = block.attn.to_qkv(x).view(32, 261, 16, 192).contiguous()
    angle = torch.randn(1, 261, 1, 32, device=device)
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    q, k, v = qkv.chunk(3, -1)
    oq = x.new_empty((32, 16, 261, 64))
    ok = torch.empty_like(oq)
    fusion._qk_bnsd[(8352,)](q, k, cos, sin, oq, ok, 261, fusion._EPS)
    probe("pack", ops.pack, (qkv, cos, sin), (oq, ok, v.transpose(1, 2).contiguous()))
    for i, (scale, w) in enumerate(((block.scale1, block.norm2.weight),
                                     (block.scale2, following.norm1.weight))):
        y = x + delta * scale
        ref = y, fusion._rms(y, w)
        probe(f"rms{i + 1}", ops.residual_rms, (x, delta, scale, w), ref)
        # Compare odd row counts against the same rows of the full invocation.
        args = x.view(-1, 1024)[:7], delta.view(-1, 1024)[:7], scale, w
        check_outputs("tail", [t.view(-1, 1024)[:7] for t in ref], ops.residual_rms(*args), log)


def check_isolation(source, decode, model, rank, log):
    import dual_die
    batch = dual_die.decode_batch
    sizes = []

    def local_batch(tiles, fn, n):
        # Preserve the shared-storage grid through eligibility checks. Rank 0
        # receives even indices, so its first batch contains global tile 10 at 5.
        assert n == 32
        if rank == 0 and outputs and not sizes:
            tiles = list(tiles)
            tiles[5] = tiles[5] * 10
        sizes.append(len(tiles))
        return batch(tiles, fn, n)

    run = source._run_tiles
    outputs = []

    def collect(tiles, fn, group):
        assert len(tiles) == 441
        result = run(tiles, fn, group)
        if rank == 0:
            pixels = torch.cat(result).cpu().contiguous()
            assert pixels.size(0) == 441 and torch.isfinite(pixels).all()
            outputs.append(pixels.view(torch.uint8))
        return result

    with patch.object(source, "_run_tiles", collect), patch.object(dual_die, "decode_batch", local_batch):
        for _ in range(2):
            sizes.clear()
            decode(model)
            assert sizes == [32] * 6 + [29 - rank], sizes
    if rank == 0:
        a, b = outputs
        assert not torch.equal(a[10], b[10])
        assert torch.equal(a[:10], b[:10]) and torch.equal(a[11:], b[11:])
        log("tile_10_x10 other_440_diff_bits=0")


def paired_decode(source, load_model, ops, rank, device, log):
    import dual_die
    import torch.distributed as dist

    z = torch.randn(1, 24, 1, 256, 256, device=device)

    def decode(model):
        try:
            return model.decode_latent(z, group=dist.group.WORLD)
        except dual_die.TilesSent:
            assert rank == 1
            return None

    dual_die.wave_p2p.set(True)
    with patch.object(ext, "current_ops", return_value=None):
        base = load_model()
        reference = decode(base)
    with observe_capture() as captures:
        calls = [0, 0]

        def count(fn, index):
            def launch(*args):
                calls[index] += 1
                return fn(*args)
            return launch

        with patch.object(ext, "current_ops", return_value=ops), (
                patch.object(ops, "pack", count(ops.pack, 0))
        ), patch.object(ops, "residual_rms", count(ops.residual_rms, 1)):
            candidate = load_model()
            actual = decode(candidate)
            log("dummy_capture_nonzeros", captures, "warm_capture_pack_rms", calls)
            assert captures == [0] and calls == [48, 94]
        if rank == 0:
            log("warm_RGB_PSNR_dB", rgb_psnr(reference, actual))
        check_isolation(source, decode, candidate, rank, log)
        initial = len(captures)
        times = [[], []]
        results = [None, None]
        for i in range(6):
            for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                dist.barrier()
                torch.npu.synchronize()
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                results[j] = decode((base, candidate)[j])
                end.record()
                end.synchronize()
                times[j].append(start.elapsed_time(end))
            if rank == 0:
                log("pair", i, "RGB_PSNR_dB", rgb_psnr(*results))
        assert len(captures) == initial
        a, b = map(statistics.median, times)
        log("formal_captures", len(captures) - initial, "samples_ms", times)
        log("base_ms", a, "candidate_ms", b, "saved_ms", a - b)
        if rank == 0:
            assert b < a, (a, b)
            log(f"r49d_vae_ms={b}")


def run_npu(cube):
    import torch_npu
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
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

    def log(*args):
        print(f"AIC={cube} rank={rank}", *args, flush=True)

    ops = ext.current_ops()
    assert ops is not None and ops.cores == cube * 2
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
        fusion.install_vae_fusion(m)
        return m

    try:
        dist.init_process_group("hccl")
        assert dist.get_world_size() == 2
        with torch.inference_mode():
            probe_kernels(load_model(), ops, device, log)
            paired_decode(source, load_model, ops, rank, device, log)
        dist.barrier()
        dist.destroy_process_group()
    finally:
        log("HBM_peak_allocated_bytes", torch.npu.max_memory_allocated(),
            "HBM_peak_reserved_bytes", torch.npu.max_memory_reserved())


if __name__ == "__main__":
    run_npu(int(sys.argv[1]))
