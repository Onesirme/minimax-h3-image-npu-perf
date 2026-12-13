"""Standalone A3 parity check against the parent v0.8 schedule."""
import importlib.util
from pathlib import Path
import sys

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plugin"))
from dit_io import pipelined_qkv
from dit_rope import rotate, rotate_into
from gate_pad import padded_norm


def original_norm():
    path = "/vllm-workspace/vllm-omni/vllm_omni/diffusion/layers/indexed_modulation.py"
    spec = importlib.util.spec_from_file_location("indexed_ref", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.indexed_gate_rms_norm_scale_shift


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(208)
    gate = original_norm()
    stream = torch.npu.Stream()

    def rand(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    def norm(x, weight):
        return torch_npu.npu_rms_norm(x, weight, epsilon=1e-6)[0]

    weight = torch_npu.npu_format_cast(rand(10752, 5376), 29)
    qw, kw = rand(128), rand(128)
    for m in (16384, 16400, 16512, 16528, 16656, 16896):
        x = rand(m, 5376)
        table = rand(m, 96)
        out = x.new_empty((m, 10752))
        size = (m + 511) // 512 * 256
        for src, dst in zip(x.split(size), out.split(size)):
            torch.mm(src, weight.t(), out=dst)
        q, k, v = out.view(m, 84, 128).chunk(3, dim=1)
        expected = (rotate(norm(q, qw), table), rotate(norm(k, kw), table), v, q, k)
        actual = pipelined_qkv(x, weight, table, qw, kw, norm, stream, rotate_into)
        diff = [(a != b).sum().item() for a, b in zip(expected, actual)]
        shift, scale, g = rand(3, 6 * 5376).chunk(6, dim=1)[:3]
        idx = torch.arange(m, device="npu", dtype=torch.int64) % 3
        args = (x, g, rand(m, 5376), rand(5376), shift, scale, idx, 1e-6)
        diff.extend((a != b).sum().item() for a, b in zip(gate(*args), padded_norm(*args)))
        print("unequal", m, diff, flush=True)
        assert not any(diff)
    print("done")


if __name__ == "__main__":
    main()
