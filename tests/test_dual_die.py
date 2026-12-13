"""Test TP2 transfers, including real two-process CPU collectives."""
import ast
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugin"))
import h3_a3
from dual_die import decode_batch, ensure_layout, pack_host, staged_views, tp2_tiles

SOURCE = Path(os.getenv("OMNI_SOURCE", ROOT.parent / "vllm-omni"))
VAE = SOURCE / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"


def upstream_tiles():
    tree = ast.parse(VAE.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("_run_tiles", "_group_world", "_assemble_tiles", "_blend")]
    scope = dict(Any=Any, dist=dist, torch=torch, Sequence=Sequence)
    exec(compile(tree, "image_vae.py", "exec"), scope)
    return SimpleNamespace(**scope)


def check_full_grid(vae):
    """Real 4K transport sizes. Synthetic decoded pixels, no model inference."""
    def _decode_tile(index):
        generator = torch.Generator().manual_seed(index + 101)
        return torch.randn(1, 3, 1, 256, 256, generator=generator).to(torch.bfloat16)

    def reconstruct(run, assemble):
        tiles = run(list(range(441)), _decode_tile, dist.group.WORLD)
        rows = [tiles[k:k+21] for k in range(0, 441, 21)]
        return assemble(rows, [64]*20, [64]*20)

    with torch.no_grad():
        reference = reconstruct(vae._run_tiles, vae._assemble_tiles)
    with torch.inference_mode():
        assembled = reconstruct(tp2_tiles(vae, 32), h3_a3.row_assembler(vae._assemble_tiles, vae._blend))
        assert assembled.shape == (1, 3, 1, 4096, 4096)
        assert torch.equal(reference, assembled)
        print(f"rank {dist.get_rank()}: 441 tiles, 4K BF16, {assembled.numel()} values match", flush=True)


def exercise(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        vae = upstream_tiles()
        seen = []

        def _decode_tile(index):
            seen.append(index)
            return torch.tensor([index, index + rank, -index, 1.0], dtype=dtype).view(1, 1, 1, 2, 2)

        with torch.no_grad():
            for dtype in (torch.bfloat16, torch.float32):
                for n, chunk in [(1, 1), (2, 1), (3, 1), (16, 2), (63, 32), (64, 32),
                                 (65, 32), (66, 32), (127, 7), (441, 32)]:
                    tiles = list(range(n))
                    seen.clear()
                    reference = vae._run_tiles(tiles, _decode_tile, dist.group.WORLD)
                    original_order = seen.copy()
                    seen.clear()
                    actual = tp2_tiles(vae, chunk)(tiles, _decode_tile, dist.group.WORLD)
                    assert seen == original_order, (rank, n, seen)
                    assert torch.equal(torch.stack(actual), torch.stack(reference)), (rank, n, chunk)
        # Match the decorator used by the upstream decode_latent entry point.
        with torch.inference_mode():
            out = tp2_tiles(vae, 3)(list(range(13)), _decode_tile, dist.group.WORLD)
            assert [t.flatten()[0].item() for t in out] == list(range(13))
            def _decode_tile(x):
                return x * 3 + rank
            for n in (3, 64, 65, 66, 441):
                inputs = list(torch.arange(n).view(n, 1, 1, 1, 1).split(1))
                out = tp2_tiles(vae, 32, 8)(inputs, _decode_tile, dist.group.WORLD)
                assert [t.item() for t in out] == [i * 3 + i % 2 for i in range(n)]
        if os.getenv("H3_TEST_4K") == "1":
            check_full_grid(vae)
    finally:
        dist.destroy_process_group()


class DualDie(unittest.TestCase):
    def test_adaln_released_before_nz(self):
        calls = []
        weight = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, ndim=2, data=None)
        layer = SimpleNamespace(weight=weight)
        block = SimpleNamespace(attn=SimpleNamespace(qkv_proj=layer, out_proj=layer),
                                mlp=SimpleNamespace(fc1=layer, fc2=layer))
        pipeline = SimpleNamespace(transformer=SimpleNamespace(blocks=[block]))
        placement = SimpleNamespace(install_table=lambda model: calls.append("install"))
        npu = SimpleNamespace(empty_cache=lambda: calls.append("empty"))
        ops = SimpleNamespace(get_npu_format=lambda w: 0,
                              npu_format_cast=lambda data, fmt: calls.append(fmt))
        with patch.dict(os.environ, {"H3_ADALN_HOST": "1"}, clear=True), \
                patch.dict(sys.modules, torch_npu=ops, dit_placement=placement), \
                patch.object(torch, "npu", npu, create=True):
            ensure_layout(pipeline)
            ensure_layout(pipeline)
        self.assertEqual(calls, ["install", "empty", 29, 29, 29, 29])

    def test_decoder_batches(self):
        seen = []

        def decode(x):
            seen.append(x.shape[0])
            return x.square()

        tiles = list(torch.randn(19, 2, 1, 4, 4).split(1))
        out = decode_batch(tiles, decode, 8)
        self.assertEqual(seen, [8, 8, 3])
        self.assertTrue(torch.equal(torch.cat(out), torch.cat(tiles).square()))
        seen.clear()
        more = tiles[:2] + [tiles[2][..., :2]]
        out = decode_batch(more, decode, 8)
        self.assertEqual(seen, [1, 1, 1])
        self.assertTrue(all(torch.equal(x.square(), y) for x, y in zip(more, out)))
        self.assertEqual(decode_batch([], decode, 8), [])

    @unittest.skipUnless(VAE.exists() and dist.is_gloo_available(), "requires Gloo and pinned Omni source")
    def test_gloo(self):
        if sys.platform == "win32":
            try:
                dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
            except RuntimeError as exc:
                if "unsupported gloo device" in str(exc):
                    self.skipTest("Windows wheel lacks Gloo transport, run this test on Linux")
                raise
        with tempfile.TemporaryDirectory() as tmp:
            url = (Path(tmp).resolve() / "rendezvous").as_uri()
            torch.multiprocessing.spawn(exercise, args=(url,), nprocs=2, join=True)

    def test_packing(self):
        for dtype in (torch.bfloat16, torch.float32, torch.float16):
            layer = nn.Sequential(nn.Linear(8, 11), nn.SiLU(), nn.Linear(11, 4)).to(dtype).eval()
            ids = [id(t) for t in layer.parameters()]
            original = {k: p.detach().clone() for k, p in layer.named_parameters()}
            x = torch.randn(4, 8, dtype=dtype)
            with torch.inference_mode():
                expected = layer(x)
                wrapped = h3_a3.HostBlock(layer)
                self.assertIsNotNone(wrapped.packed)
                flat, layout = wrapped.packed
                self.assertEqual(ids, [id(t) for t in layer.parameters()])
                views = staged_views(wrapped.packed, "cpu")
                for k, start, end, shape in layout:
                    self.assertEqual(start * flat.element_size() % 512, 0)
                    self.assertEqual(views[k].untyped_storage().data_ptr(), flat.untyped_storage().data_ptr())
                    self.assertTrue(torch.equal(original[k], views[k]))
                for _ in range(2):
                    self.assertTrue(torch.equal(expected, wrapped(x)))
                self.assertEqual(wrapped(x.to("meta")).device.type, "meta")
                self.assertTrue(torch.equal(expected, wrapped(x)))

    def test_pack_fallback(self):
        layer = nn.Linear(3, 4)
        layer.weight.data = layer.weight.data.t().contiguous().t()
        self.assertIsNone(pack_host(layer))
        layer = nn.Linear(4, 8)
        layer.bias.data = layer.bias.data.double()
        self.assertIsNone(pack_host(layer))
        self.assertIsNone(pack_host(nn.BatchNorm1d(3)))

    def test_tail_and_wait(self):
        order = []
        def _decode_tile(i):
            order.append(i)
            return torch.tensor([i + 1])
        def gather(out, send, group, async_op):
            self.assertTrue(async_op)
            order.append("start")
            out[send.size(0):].copy_(send)
            out[:send.size(0)].copy_(send - 1)
            if len(order) > 4:
                self.assertEqual(send[-1].item(), 0)
            return SimpleNamespace(wait=lambda: order.append("wait"))
        fake = SimpleNamespace(_group_world=lambda g: (2, 1), _run_tiles=lambda *a: "native",
                               dist=SimpleNamespace(all_gather_into_tensor=gather))
        run = tp2_tiles(fake, 2)
        with torch.inference_mode():
            run(list(range(7)), _decode_tile, None)
            self.assertEqual(order, [1, 3, "start", 5, "wait", "start", "wait"])
            self.assertEqual(run(list(range(3)), lambda v: v, None), "native")

    def test_exception_drains_work(self):
        calls = []
        def _decode_tile(i):
            if i == 2:
                raise RuntimeError("decode failed")
            return torch.ones(1)
        def gather(out, send, **kwargs):
            out.zero_()
            return SimpleNamespace(wait=lambda: calls.append(1))
        fake = SimpleNamespace(_group_world=lambda g: (2, 0), _run_tiles=lambda *a: None,
                               dist=SimpleNamespace(all_gather_into_tensor=gather))
        with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "decode failed"):
            tp2_tiles(fake, 1)(list(range(4)), _decode_tile, None)
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
