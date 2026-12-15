"""Narrow, per-layer overrides for unquantized TP2 image inference."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os

import torch


@dataclass
class _PackScope:
    impl: object
    used: int
    packed: tuple | None = None
    restore: object = None
    children: tuple = ()


_pack_scope = ContextVar("h3_qkv_pack", default=None)


def fuse_qkv_pack(attn, x, table, spans, scope):
    """Project compact rows once and consume each document's BNSD heads separately."""
    if (not hasattr(attn, "_h3_qkv_pack") or os.getenv("H3_CATLASS_QKV_PACK") != "1"
            or getattr(attn, "to_gate_compress", None) is not None
            or x.device.type != "npu" or x.dtype != torch.bfloat16
            or x.ndim != 2 or x.shape[1] != 5376 or not x.is_contiguous()
            or table is None or table.shape != (len(x), 96) or not table.is_contiguous()
            or table.dtype != x.dtype or table.device != x.device or not 1 <= len(spans) <= 3):
        return None
    requests = []
    offset = 0
    for start, end, used, _ in spans:
        total = end - start
        pad = (total + 255) // 256 * 256
        if start != offset or not 0 < used <= total or (used + 255) // 256 * 256 != pad:
            return None
        requests.append((total, used, pad))
        offset = end
    if offset != len(x):
        return None
    if os.getenv("H3_M12_FA") == "1":
        from catlass_fa import load as load_m12, run_bsnd, run_bsnd_batch
        if load_m12() is not None:
            heads = attn._h3_qkv_pack(x, table, requests, v_fp16=2)
            out = x.new_empty((len(x), 28, 128))
            if len(requests) > 1 and run_bsnd_batch(heads, out, requests):
                return out
            offset = 0
            for group, (total, used, _) in zip(heads, requests, strict=True):
                if not run_bsnd(group[0], group[1], group[2], out[offset:offset + used], used):
                    return None
                if used < total:
                    out[offset + used:offset + total].zero_()
                offset += total
            return out

    from laser_io import laser_prepacked

    children = scope.children or (scope,)
    heads = attn._h3_qkv_pack(x, table, requests, v_fp16=True)
    parts = []
    for child, group, (total, used, _) in zip(children, heads, requests, strict=True):
        child.packed = (*group, total, used)
        parts.append(laser_prepacked(*child.packed, child.impl.softmax_scale).squeeze(0))
        child.packed = None
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def wrap_pack_forward(attn, impl, layer_index):
    original = attn.forward
    scale = original.__globals__.get("MINIMAX_H3_LASER_INPUT_SCALE")

    @wraps(original)
    def forward(x, **kw):
        used = kw.get("max_seqlen")
        cu = kw.get("cu_seqlens")
        scope = None
        requests = kw.get("num_requests", 1)
        if (
            not torch.is_grad_enabled()
            and all(os.getenv(key) == "1" for key in (
                "H3_QKV_PACK_FUSE", "H3_LASER_IO", "H3_DIT_ROPE", "H3_QKV_PIPE"))
            and os.getenv("MINDIE_SD_FA_TYPE") == "ascend_laser_attention"
            and getattr(attn, "vdn", None) is None and kw.get("vdn_window") is None
            and kw.get("reference_kv_state") is None and not kw.get("reference_kv_compact")
            and kw.get("reference_kv_layer_index", layer_index) == layer_index
            and kw.get("attn_metadata") is None and scale == 256
            and kw.get("sp_seq_lens") is None
            and not attn.attention.use_ring
            and attn.attention.effective_attention()[0] is impl
            and x.ndim == 2 and 16384 <= len(x) <= 98304
            and kw.get("packed_total") in (None, len(x))
            and isinstance(used, int) and 0 < used <= len(x) and cu is not None
        ):
            spans = [(0, len(x), used, cu)]
            if requests > 1:
                from image_wave import _layout
                spans = (_layout.get() or {}).get(len(x), ())
            children = []
            for start, end, valid, bounds in spans:
                if not (16384 <= end - start <= 32768 and 0 < valid <= end - start):
                    break
                extra = dict(cu_seqlens_q=bounds, cu_seqlens_k=bounds,
                             max_seqlen_q=valid, max_seqlen_k=valid)
                probe = x[start:end].unsqueeze(0)
                if impl._resolve_packed_seq_npu(probe, probe, extra) is None:
                    break
                children.append(_PackScope(impl, valid))
            if len(children) == len(spans) == requests:
                scope = children[0] if requests == 1 else _PackScope(impl, used, children=tuple(children))
                out = fuse_qkv_pack(attn, x, kw.get("rope_table"), spans, scope)
                if out is not None:
                    return attn.out_proj(out.reshape(len(x), 3584))[0]
        token = _pack_scope.set(scope)
        try:
            return original(x, **kw)
        finally:
            _pack_scope.reset(token)

    attn.forward = forward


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
        scope = _pack_scope.get()
        packed = None
        if scope is not None and scope.impl is impl:
            packed, scope.packed = scope.packed, None
        if supports_laser(query, key, value, extra):
            lengths = impl._resolve_packed_seq_npu(query, key, extra)
            if lengths is not None:
                used = lengths[1][0]
                if 0 < used <= key.shape[1]:
                    notify("laser", query.shape[1], used)
                    if packed is not None and packed[3:] == (query.shape[1], used):
                        from laser_io import laser_prepacked

                        notify("qkv_pack_fuse", query.shape[1], used)
                        return laser_prepacked(*packed, impl.softmax_scale)
                    if scope is not None and scope.impl is impl and scope.restore is not None:
                        query, key = scope.restore(query, key)
                    return kernel(query, key, value, used, impl.softmax_scale)
        if scope is not None and scope.impl is impl and scope.restore is not None:
            query, key = scope.restore(query, key)
        return original(query, key, value, extra)

    impl._forward_prefix_kv_slice_npu = prefix


def local_projection(layer, x):
    # Only the local inference-only, unquantized QKV shard is eligible.
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    return (
        len(x) <= 98304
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


def pipelined_qkv_pack(x, weight, table, qw, kw, norm, side, used, packed=None, eps=None):
    from ctypes import c_float
    from ascendc_runtime import run
    from dit_rope import rotate_pack_into
    from laser_io import pack_v_chunk

    main = torch.npu.current_stream(x.device)
    total = len(x)
    size = (total + 1023) // 1024 * 256
    if packed is None:
        packed = x.new_empty((total, 10752))
    q, k, v = packed.view(total, 84, 128).chunk(3, dim=1)
    qh = x.new_empty((1, 28, (total + 255) // 256 * 256, 128))
    kh = x.new_empty((1, 28, (used + 255) // 256 * 256, 128))
    vh = torch.empty_like(kh, dtype=torch.float16)
    try:
        for start in range(0, total, size):
            rows = slice(start, min(start + size, total))
            torch.mm(x[rows], weight.t(), out=packed[rows])
            side.wait_stream(main)
            with torch.npu.stream(side):
                count = min(size, qh.shape[2] - start)
                if (eps is not None and 0 < used <= total and table.shape == (total, 96)
                        and qh.shape == kh.shape and qw.numel() == kw.numel() == 128
                        and run("pack", (packed, qw, kw, table, qh, kh, vh),
                                start, count, total, used, qh.shape[2], c_float(eps))):
                    continue
                rotate_pack_into(norm(q[rows], qw), table, qh, start, total, count)
                count = min(size, kh.shape[2] - start)
                if count > 0:
                    rotate_pack_into(norm(k[rows], kw), table, kh, start, used, count)
                    pack_v_chunk(packed, vh, start, used, count)
    except BaseException:
        side.synchronize()
        raise
    finally:
        main.wait_stream(side)
    return (qh, kh, vh), (q, k, v)


def wrap_project(attn, apply_rope, notify, stream=None):
    original = attn._project_qkv

    @wraps(original)
    def project(x, rope_table, vdn_window=None):
        if (
            torch.is_grad_enabled()
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not 16384 <= len(x) <= 98304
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
                scope = _pack_scope.get()
                if scope is not None and scope.impl is attn.attention.attention:
                    qw, kw = attn.q_norm.weight, attn.k_norm.weight

                    def pack(child, rows, buf=None):
                        table = rope_table[rows]
                        heads, raw = pipelined_qkv_pack(
                            x[rows], layer.weight, table, qw, kw, norm, stream, child.used, buf, eps=eps)
                        child.packed = (*heads, len(table), child.used)

                        # Restore only this document on a late metadata mismatch.
                        def restore(query, key):
                            return (apply_rope(norm(query[0], qw), table).unsqueeze(0),
                                    apply_rope(norm(key[0], kw), table).unsqueeze(0))

                        child.restore = restore
                        return raw

                    if scope.children:
                        from image_wave import _layout
                        packed = x.new_empty((len(x), 10752))
                        for child, (start, end, _, _) in zip(scope.children, _layout.get()[len(x)], strict=True):
                            pack(child, slice(start, end), packed[start:end])
                        q, k, v = packed.view(len(x), 84, 128).chunk(3, dim=1)
                        notify("wave_qkv_pack", len(x), len(scope.children))
                    else:
                        q, k, v = pack(scope, slice(None))
                    return q, k, v, q, k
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
            label = "used" if name == "qkv_pack_fuse" else "size"
            print(f"[H3] DiT {name} rows={length} {label}={size}", flush=True)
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
            if use_rope and stream is not None and hasattr(attn, "_project_qkv"):
                wrap_pack_forward(attn, impl, block.layer_index)
        if use_rope and hasattr(attn, "_project_qkv"):
            wrap_project(attn, rotate, notify, stream)
