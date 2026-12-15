"""Keep native eight-image linear shapes inside a 32-tile VAE decode."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import os
import threading
import weakref

import torch
from torch import nn


_locks = weakref.WeakKeyDictionary()
_locks_guard = threading.Lock()


def _tile_grid(tiles):
    if len(tiles) != 441:
        return False
    first = tiles[0]
    if (not isinstance(first, torch.Tensor) or first.device.type != "npu"
            or first.dtype != torch.float32 or first.storage_offset() != 0):
        return False
    storage = first.untyped_storage().data_ptr()
    # The stitch path packs all windows into one contiguous, disjoint grid.
    packed = first.is_contiguous()
    stride = (6144, 256, 256, 16, 1) if packed else (1572864, 65536, 65536, 256, 1)
    for index, tile in enumerate(tiles):
        offset = index * 6144 if packed else (index // 21) * 12 * 256 + (index % 21) * 12
        if (not isinstance(tile, torch.Tensor) or tuple(tile.shape) != (1, 24, 1, 16, 16)
                or tile.dtype != first.dtype or tile.device != first.device
                or tile.stride() != stride
                or tile.untyped_storage().data_ptr() != storage
                or tile.storage_offset() != offset):
            return False
    return True


def _native_linears(source, owner, device):
    if (type(owner) is not getattr(source, "MiniMaxH3ImageVAE", None)
            or owner.training or not owner.decoder_tiling or owner.tile_size != 256
            or owner.tile_overlap_min != 64 or owner.latent_channels != 24):
        return None
    decoder = owner.decoder
    if (type(decoder) is not getattr(source, "_ViT2dDecoder", None)
            or decoder.patch_size != 16
            or tuple(decoder.register_tokens.shape) != (1, 4, 1024)
            or len(decoder.transformer_blocks) != 24
            or type(owner.post_quant_conv) is not nn.Conv2d
            or owner.post_quant_conv.training):
        return None
    conv = owner.post_quant_conv
    if (tuple(conv.weight.shape) != (24, 24, 1, 1) or conv.stride != (1, 1)
            or conv.padding != (0, 0) or conv.dilation != (1, 1) or conv.groups != 1):
        return None
    fused = os.getenv("H3_VAE_FUSION") == "1" and getattr(decoder, "_h3_vae_fusion", False)
    # Only the full-batch fusion wrapper may replace decoder.forward.
    if "forward" in decoder.__dict__ and not (
            fused and os.getenv("H3_VAE_FULL_BATCH") == "1"
            and decoder.forward is getattr(decoder, "_h3_fused_forward", None)):
        return None
    for root in (conv, decoder):
        for module in root.modules():
            if module.training or module._forward_hooks:
                return None
            if "forward" in module.__dict__ and not (
                    fused and module.forward is getattr(module, "_h3_fused_forward", None)):
                return None
            if module._forward_pre_hooks and not (
                    fused and module is decoder and list(module._forward_pre_hooks.values())
                    == [decoder._h3_fusion_prepare]):
                return None
    if any(type(block) is not getattr(source, "_TransformerBlock", None)
           or type(block.attn) is not getattr(source, "_Attention", None)
           or type(block.ff) is not getattr(source, "_FeedForward", None)
           for block in decoder.transformer_blocks):
        return None
    expected = {"x_embedder": (24, 1024), "proj_out": (1024, 768)}
    for index in range(24):
        for suffix, shape in (("attn.to_qkv", (1024, 3072)), ("attn.to_out", (1024, 1024)),
                              ("ff.w1", (1024, 8192)), ("ff.w2", (4096, 1024))):
            expected[f"transformer_blocks.{index}.{suffix}"] = shape
    linears = {name: module for name, module in decoder.named_modules() if isinstance(module, nn.Linear)}
    if linears.keys() != expected.keys():
        return None
    for name, module in linears.items():
        if (type(module) is not nn.Linear or "forward" in module.__dict__
                or module._forward_hooks or module._forward_pre_hooks
                or (module.in_features, module.out_features) != expected[name]):
            return None
    if any(p.device != device or p.dtype != torch.bfloat16
           for module in (owner.post_quant_conv, decoder) for p in module.parameters()):
        return None
    return linears


def _eligible(source, tiles, fn, chunk, batch):
    owner = getattr(fn, "__self__", None)
    if (chunk != 32 or batch != 8 or not torch.is_inference_mode_enabled()
            or torch.is_grad_enabled() or owner is None or not _tile_grid(tiles)
            or getattr(fn, "__func__", None) is not getattr(type(owner), "_decode_tile", None)
            or "_decode_tile" in owner.__dict__):
        return None
    if not torch.is_autocast_enabled("npu") or torch.get_autocast_dtype("npu") != torch.bfloat16:
        return None
    linears = _native_linears(source, owner, tiles[0].device)
    return (owner, linears) if linears is not None else None


class _Unsupported(Exception):
    pass


class _Request:
    def __init__(self, owner, fn, linears):
        self.owner, self.fn, self.linears = owner, fn, linears
        self.thread = threading.get_ident()
        self.active = False
        self.depth = 0
        self.batch = 0
        self.batches = []
        self.calls = {name: 0 for name in linears}
        self.chunks = 0
        self.fallback = False
        self.saved = []

    def replace(self, module, forward):
        self.saved.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))
        module.forward = forward

    def install(self):
        native_decoder = self.owner.decoder.forward
        def decoder(*args, **kwargs):
            if threading.get_ident() != self.thread:
                return native_decoder(*args, **kwargs)
            self.depth += 1
            try:
                return native_decoder(*args, **kwargs)
            finally:
                self.depth -= 1
        self.replace(self.owner.decoder, decoder)
        for name, module in self.linears.items():
            def wrap(x, original=module.forward, key=name):
                if (threading.get_ident() != self.thread or not self.active or self.depth != 1
                        or x.shape[0] <= 8):
                    return original(x)
                if (x.ndim != 3 or x.shape[0] != self.batch or x.shape[1] not in (256, 261)
                        or x.device != self.owner.post_quant_conv.weight.device or x.dtype != torch.bfloat16):
                    raise _Unsupported("unexpected decoder linear input")
                parts = x.split(8, dim=0)  # Preserve each view's original strides, including ff.w2.
                self.calls[key] += 1
                self.chunks += len(parts)
                return torch.cat([original(part) for part in parts], dim=0)
            self.replace(module, wrap)

    def install_fused_tails(self, linears):
        from vae_fusion import EXACT_FULL32_SUFFIXES, _split8

        for name, module in linears.items():
            if not name.endswith(EXACT_FULL32_SUFFIXES):
                continue

            def wrap(x, original=module.forward):
                # Fused FF w1 already passes individual slices on the tail.
                if (threading.get_ident() != self.thread or not self.active
                        or self.batch == 32 or x.size(0) != self.batch):
                    return original(x)
                return _split8(original, x)
            self.replace(module, wrap)

    def restore(self):
        for module, existed, previous in reversed(self.saved):
            if existed:
                module.forward = previous
            else:
                del module.forward

    def native8(self, z):
        return torch.cat([self.fn(part) for part in z.split(8, dim=0)], dim=0)

    def decode(self, z):
        if self.active or threading.get_ident() != self.thread:
            return self.fn(z)
        if len(z) != 32:
            return self.native8(z)
        if self.fallback or tuple(z.shape) != (32, 24, 1, 16, 16):
            self.fallback = True
            return self.native8(z)
        self.batches.append(z.shape[0])
        self.batch, self.active = z.shape[0], True
        try:
            return self.fn(z)
        except _Unsupported:
            self.fallback = True
        finally:
            self.active = False
        return self.native8(z)


@contextmanager
def split_linear_decode(source, tiles, fn, chunk, batch):
    """One instance/request patch. Other threads and nested decoders stay native."""
    full = os.getenv("H3_VAE_FULL_BATCH") == "1" and os.getenv("H3_VAE_FUSION") == "1"
    prepared = (_eligible(source, tiles, fn, chunk, batch)
                if full or os.getenv("H3_VAE_SPLIT_LINEAR", "0") == "1" else None)
    if prepared is None:
        yield fn, batch
        return
    owner, linears = prepared
    if full and getattr(owner.decoder, "_h3_vae_fusion", False):
        # tp2_tiles already supplies each rank's 32, 29 or 28 tiles in order.
        yield fn, 32
        return
    with _locks_guard:
        lock = _locks.setdefault(owner, threading.Lock())
    if not lock.acquire(blocking=False):
        yield fn, batch
        return
    # Keep the outer 32-tile transport without wrapping decoder.forward a second time.
    fused = os.getenv("H3_VAE_FUSION") == "1" and getattr(owner.decoder, "_h3_vae_fusion", False)
    request = _Request(owner, fn, {} if fused else linears)
    success = False
    try:
        if fused:
            request.install_fused_tails(linears)
        else:
            request.install()
        yield request.decode, 32
        success = True
    finally:
        request.restore()
        lock.release()
        hit = success and not request.fallback and bool(request.batches) and all(
            count == len(request.batches) for count in request.calls.values())
        if fused:
            hit = hit and getattr(owner.decoder, "_h3_fusion_ready", False)
            stats = "fusion=1"
        else:
            stats = f"linears={len(linears)} calls={sum(request.calls.values())} chunks={request.chunks}"
        print(f"[H3] VAE split linear: tiles=441 outer={','.join(map(str, request.batches))} "
              f"{stats} hit={int(hit)} fallback={int(request.fallback)}", flush=True)


local_owner = ContextVar("h3_local_vae", default=None)


def local_tiles(source):
    """Handle group-free wave images inside the normal TP2 wrapper."""
    from dual_die import decode_batch
    native = source._run_tiles

    @wraps(native)
    def run(tiles, fn, group):
        owner = local_owner.get()
        if (group is not None or owner is None or len(tiles) != 441
                or getattr(fn, "__self__", None) is not owner
                or getattr(fn, "__name__", None) != "_decode_tile"):
            return native(tiles, fn, group)
        # Match the two rank-local sequences, including their 29/28 tails.
        result = [None] * len(tiles)
        with split_linear_decode(source, tiles, fn, 32, 8) as (decode, batch):
            print(f"[H3] local VAE tiles=441 batch={batch}", flush=True)
            for parity in (0, 1):
                result[parity::2] = decode_batch(tiles[parity::2], decode, batch)
        return result

    return run
