"""Explicit standalone checks on an idle A3, never executed on service launch."""

from pathlib import Path
import sys
import torch
import torch_npu
import mindiesd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plugin"))
from dit_rope import rotate
from laser_io import laser


def check(label, a, b):
    errors = (a != b).sum().item()
    print(label, "shape", tuple(a.shape), "unequal", errors, flush=True)
    assert a.dtype == b.dtype and a.shape == b.shape and errors == 0


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(771)

    def rand(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    w = torch_npu.npu_format_cast(rand(10752, 5376), 29)
    for total, used in ((16384, 16384), (16400, 16384), (16512, 16499),
                        (16528, 16527), (16656, 16641)):
        print("case", total, used, flush=True)
        x = rand(total, 5376)
        ref = torch.nn.functional.linear(x, w)
        rows = (total + 511) // 512 * 256
        z = torch.empty_like(ref)
        for a, b in zip(x.split(rows), z.split(rows)):
            torch.mm(a, w.t(), out=b)
        check("projection", z, ref)
        q, k, v = ref.view(1, total, 84, 128).chunk(3, 2)
        theta = torch.randn(total, 48, device="npu")
        table = torch.cat((theta.cos(), theta.sin()), -1).bfloat16()
        cs = [p[None, :, None].repeat(1, 1, 1, 2) for p in table.chunk(2, -1)]

        def norm_rotate(y):
            a = torch_npu.npu_rms_norm(y[0], rand(128), epsilon=1e-6)[0]
            r = torch_npu.npu_rotary_mul(a[None, ..., :96], *cs)[0]
            b = rotate(a, table)
            check("rotation", b, torch.cat((r, a[..., 96:]), -1))
            return b[None]

        q, k = norm_rotate(q), norm_rotate(k)
        scale = 128**-0.5
        ref_out = mindiesd.attention_forward(
            q / 256, k[:, :used] / 256, v[:, :used] / 256, scale=scale * 65536,
            opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD")
        check("laser", laser(q, k, v, used, scale), ref_out * 256)
    print("done", flush=True)


if __name__ == "__main__":
    main()
