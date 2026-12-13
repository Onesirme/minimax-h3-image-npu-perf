"""Narrow, per-layer overrides for unquantized TP2 image inference."""

from functools import wraps
import os

import torch


def supports_laser(q, k, v, extra):
    return (
        not torch.is_grad_enabled()
        and q.device.type == "npu"
        and extra.get("laser_input_scale") == 256
        and q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.shape[0] == 1
        and 16384 <= q.shape[1] <= 32768
        and q.shape[2:] == (28, 128)
        and all(
            x.dtype == torch.bfloat16
            and x.device == q.device
            and x.stride()[2:] == (128, 1)
            and 3584 <= x.stride(1) <= 10752
            for x in (q, k, v)
        )
    )


def wrap_laser(impl, kernel, notify):
    original = impl._forward_prefix_kv_slice_npu

    @wraps(original)
    def prefix(query, key, value, extra):
        if supports_laser(query, key, value, extra):
            lengths = impl._resolve_packed_seq_npu(query, key, extra)
            if lengths is not None:
                used = lengths[1][0]
                if 0 < used <= key.shape[1]:
                    notify("laser", query.shape[1], used)
                    return kernel(query, key, value, used, impl.softmax_scale)
        return original(query, key, value, extra)

    impl._forward_prefix_kv_slice_npu = prefix


def local_projection(layer, x):
    # Only the local inference-only, unquantized QKV shard is eligible.
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    return (
        len(x) < 32768
        and x.shape[1] == 5376
        and x.is_contiguous()
        and layer.weight.shape == (10752, 5376)
        and layer.weight.dtype == x.dtype
        and layer.bias is None
        and not getattr(layer, "gather_output", True)
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
    )


def pipelined_qkv(x, weight, table, qw, kw, norm, stream, rotate_into):
    # All storage that escapes the function belongs to the main stream.
    main = torch.npu.current_stream(x.device)
    n = len(x)
    size = (n + 1023) // 1024 * 256
    packed = x.new_empty((n, 10752))
    qr = x.new_empty((n, 28, 128))
    kr = torch.empty_like(qr)
    q, k, v = packed.view(n, 84, 128).chunk(3, dim=1)
    try:
        for start in range(0, n, size):
            rows = slice(start, min(start + size, n))
            torch.mm(x[rows], weight.t(), out=packed[rows])
            stream.wait_stream(main)
            with torch.npu.stream(stream):
                rotate_into(norm(q[rows], qw), table[rows], qr[rows])
                rotate_into(norm(k[rows], kw), table[rows], kr[rows])
    finally:
        main.wait_stream(stream)
    return qr, kr, v, q, k


def wrap_project(attn, apply_rope, notify, stream=None):
    original = attn._project_qkv

    @wraps(original)
    def project(x, rope_table, vdn_window=None):
        if (
            torch.is_grad_enabled()
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not 16384 <= len(x) <= 65535
            or rope_table is None
            or rope_table.shape != (len(x), 96)
            or rope_table.dtype != x.dtype
            or rope_table.device != x.device
            or not rope_table.is_contiguous()
            or vdn_window is not None
        ):
            return original(x, rope_table, vdn_window)
        import torch_npu

        eps = attn.q_norm.variance_epsilon

        def norm(z, weight):
            return torch_npu.npu_rms_norm(z, weight.contiguous(), epsilon=eps)[0]

        notify("rope", len(x), 96)
        layer = attn.qkv_proj
        if local_projection(layer, x):
            if stream is not None:
                from dit_rope import rotate_into

                notify("pipelined_qkv", len(x), 4)
                return pipelined_qkv(
                    x,
                    layer.weight,
                    rope_table,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    norm,
                    stream,
                    rotate_into,
                )
            size = (len(x) + 511) // 512 * 256
            notify("qkv", len(x), size)
            packed = x.new_empty((len(x), 10752))
            for a, b in zip(x.split(size), packed.split(size)):
                torch.mm(a, layer.weight.t(), out=b)
        else:
            packed = layer(x)[0]
        q, k, v = packed.view(len(x), 84, 128).chunk(3, dim=1)
        qr = apply_rope(norm(q, attn.q_norm.weight), rope_table)
        kr = apply_rope(norm(k, attn.k_norm.weight), rope_table)
        return qr, kr, v, q, k

    attn._project_qkv = project


def install_io(model, use_laser, use_rope):
    seen = set()

    def notify(name, length, size):
        if name not in seen:
            print(f"[H3] DiT {name} rows={length} size={size}", flush=True)
            seen.add(name)

    if use_laser:
        from laser_io import laser
    if use_rope:
        from dit_rope import rotate

        stream = torch.npu.Stream() if os.getenv("H3_QKV_PIPE") == "1" else None
    for block in model.blocks:
        attn = block.attn
        if (
            getattr(attn, "vdn", None) is not None
            or attn.num_heads != 28
            or attn.num_kv_heads != 28
            or attn.head_dim != 128
        ):
            continue
        impl = getattr(attn.attention, "attention", None)
        if (
            use_laser
            and hasattr(impl, "_forward_prefix_kv_slice_npu")
            and hasattr(impl, "_resolve_packed_seq_npu")
        ):
            wrap_laser(impl, laser, notify)
        if use_rope and hasattr(attn, "_project_qkv"):
            wrap_project(attn, rotate, notify, stream)
