"""Align only the FC1 gate output. Tail padding helpers are for Tier-0 comparisons."""
from functools import wraps
import os

import torch

_seen = set()


def enabled(x):
    return (os.getenv("H3_PAD_256") == "1" and not torch.is_grad_enabled()
            and x.ndim == 2 and x.device.type == "npu" and x.dtype == torch.bfloat16
            and x.is_contiguous() and 16384 <= len(x) <= 98304 and len(x) % 256 != 0)


def aligned(m):
    return (m + 255) // 256 * 256


def report(name, m):
    if name not in _seen:
        print(f"[H3] pad256 active {name} rows={m} padded={aligned(m)}", flush=True)
        _seen.add(name)


def cat_rows(x):
    return torch.cat((x, x.new_zeros((aligned(len(x)) - len(x), x.shape[1]))))


def gate_output(r):
    # The gate writes all real rows directly into this allocation on its side stream.
    full = r.new_empty((aligned(len(r)), r.shape[1]))
    full[len(r):].zero_()
    view = full[:len(r)]
    view._h3_fc1_padded = full
    return view


def mm_tail(x, weight, dst, name):
    """dst can include a private padded tail, never pad an adjacent document."""
    m = len(x)
    report(name, m)
    padded = cat_rows(x)
    if len(dst) == len(padded):
        torch.mm(padded, weight.t(), out=dst)
    else:
        dst.copy_(torch.mm(padded, weight.t())[:m])


def wrap_fc1(layer):
    native = layer.forward

    @wraps(native)
    def forward(x):
        if (not enabled(x) or layer.bias is not None or layer.weight.dtype != x.dtype
                or layer.weight.shape != (14336, 5376) or x.shape[1] != 5376
                or getattr(layer, "gather_output", False)):
            return native(x)
        padded = getattr(x, "_h3_fc1_padded", None)
        if padded is None:
            return native(x)
        if "fc1" not in _seen:
            print(f"[H3] pad256 active fc1 rows={len(x)} padded={len(padded)} "
                  f"zero_copy={x.data_ptr() == padded.data_ptr()}", flush=True)
            _seen.add("fc1")
        try:
            y = torch.mm(padded, layer.weight.t())[:len(x)]
        finally:
            del x._h3_fc1_padded
            del padded
        return (y, None) if layer.return_bias else y

    layer.forward = forward
