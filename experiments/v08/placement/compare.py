"""Compare four local projections against two HCCL shards on an idle A3."""
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from torch.nn.functional import linear

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plugin"))
from dit_placement import LocalProjection


def gather(x, dim=0):
    out = x.new_empty((x.size(0) * 2, *x.shape[1:]))
    dist.all_gather_into_tensor(out, x)
    shape = list(x.shape)
    shape[dim] *= 2
    return out.view(2, *x.shape).movedim(0, dim % x.ndim).reshape(shape)


def measure(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(7):
        dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(16):
            fn()
        torch.npu.synchronize()
        times.append(1000 * (time.perf_counter() - start) / 16)
    value = torch.tensor([median(times)], device="npu")
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return round(value.item(), 5)


@torch.no_grad()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 2
    base = Path(sys.argv[1]) / "transformer"
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    def get(name):
        with safe_open(str(base / index[name]), framework="pt") as f:
            return f.get_tensor(name)

    torch.manual_seed(808)
    for name, lengths, row in (
        ("video_patch_proj", [16384], False),
        ("condition_proj", [1, 31, 32, 64, 119, 120, 128, 144, 255, 256, 512], False),
        ("time_embedder.proj_in", [1, 2], False),
        ("time_embedder.proj_out", [1, 2], True),
    ):
        weight = get(name + ".weight")
        bias = get(name + ".bias")
        w = weight.chunk(2, dim=int(row))[rank].contiguous().npu()
        b = (bias if row else bias.chunk(2)[rank]).npu()
        replica = LocalProjection(SimpleNamespace(weight=w, bias=b), gather, row)
        for n in lengths:
            x = torch.randn(n, weight.size(1), dtype=w.dtype).npu()
            def tp():
                if not row:
                    return gather(linear(x, w, b), dim=1)
                y = linear(x.chunk(2, dim=1)[rank].contiguous(), w, b if rank == 0 else None)
                dist.all_reduce(y)
                return y
            def local():
                return replica(x)[0]
            ref, actual = tp(), local()
            diff = (ref != actual).sum().view(1).int()
            dist.all_reduce(diff, op=dist.ReduceOp.MAX)
            before, after = measure(tp), measure(local)
            if rank == 0:
                print("PROBE", name, n, str(w.dtype), "different", diff.item(),
                      "TP2_ms", before, "local_ms", after, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
