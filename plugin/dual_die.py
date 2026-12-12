"""TP2 transport optimizations for the Ascend MiniMax-H3-Image pipeline."""
from functools import wraps

import torch


def pack_host(block):
    """Rebase dense frozen CPU parameters onto one aligned backing store.

    Called on an already loaded layer. Do not change Parameter identities,
    casting policy, TP order, or any of the original weight-loader methods.
    """
    params = list(block.named_parameters())
    if not params or any(True for _ in block.buffers()):
        return None
    dtype = params[0][1].dtype
    if dtype not in (torch.bfloat16, torch.float32, torch.float16):
        return None
    layout = []
    end = 0
    alignment = 512 // params[0][1].element_size()
    for name, p in params:
        if p.device.type != "cpu" or p.dtype != dtype or not p.is_contiguous() or not p.numel():
            return None
        start = (end + alignment - 1) // alignment * alignment
        end = start + p.numel()
        layout.append((name, start, end, p.shape))
    # Only one layer of additional storage is live while replacing old shards.
    flat = torch.empty(end, dtype=dtype, device="cpu")
    with torch.no_grad():
        last = 0
        for (_, p), (_, start, end, shape) in zip(params, layout):
            if last < start:
                flat[last:start].zero_()
            flat[start:end].view(shape).copy_(p)
            last = end
        for (_, p), (_, start, end, shape) in zip(params, layout):
            p.data = flat[start:end].view(shape)
    return flat, layout


def staged_views(packed, device):
    flat, layout = packed
    # One copy on the current stream. The following layer consumes these
    # views on that same stream. No second persistent device weight bank.
    resident = flat.to(device=device, non_blocking=False)
    return {name: resident[start:end].view(shape) for name, start, end, shape in layout}


def decode_batch(tiles, fn, batch):
    """Stack independent single-image tiles only along the decoder batch axis."""
    outputs = []
    for start in range(0, len(tiles), batch):
        part = tiles[start:start + batch]
        first = part[0]
        if (len(part) == 1 or first.ndim != 5 or first.shape[0] != 1
                or any(t.shape != first.shape or t.device != first.device or t.dtype != first.dtype
                       for t in part[1:])):
            outputs.extend(fn(tile) for tile in part)
            continue
        decoded = fn(torch.cat(part, dim=0))
        if decoded.shape[0] != len(part):
            raise ValueError("VAE decoder changed tile batch size")
        outputs.extend(decoded.split(1, dim=0))
    return outputs


def tp2_tiles(vae, chunk, batch=1):
    """Overlap one TP2 gather with the next chunk of native tile decodes."""
    native = vae._run_tiles

    @wraps(native)
    def run(tiles, fn, group):
        world, rank = vae._group_world(group)
        if (world != 2 or len(tiles) < 2 or hasattr(fn, "map")
                or getattr(fn, "__name__", None) != "_decode_tile" or torch.is_grad_enabled()):
            return native(tiles, fn, group)
        total = len(tiles)
        result = [None] * total
        pending = None
        template = None

        def finish(job):
            # Keep the input tensor alive through the wait. Place only views
            # into result so no second copy of the gathered pixels is needed.
            work, send, recv, base, valid = job
            work.wait()
            stride = send.shape[0]
            for i, tile in enumerate(recv.unbind(0)):
                dst = 2 * (i % stride) + i // stride
                if dst < valid:
                    result[base + dst] = tile

        try:
            for base in range(0, total, 2 * chunk):
                valid = min(total - base, 2 * chunk)
                count = (valid + 1) // 2
                mine = tiles[base + rank:base + valid:2]
                local = decode_batch(mine, fn, batch) if batch > 1 else [fn(tile) for tile in mine]
                # A one-tile final chunk has no local tile on rank 1.
                if template is None:
                    template = local[0]
                if any(t.shape != template.shape or t.dtype != template.dtype
                       or t.device != template.device for t in local):
                    raise ValueError("inconsistent VAE tile outputs")
                send = template.new_empty((count, *template.shape))
                if local:
                    torch.stack(local, out=send[:len(local)])
                if len(local) < count:
                    send[len(local):].zero_()
                del local
                if pending is not None:
                    previous, pending = pending, None
                    finish(previous)
                    del previous
                # Some backends complete the write on a thread outside
                # inference mode. Allocate a normal destination for that write.
                with torch.inference_mode(False):
                    recv = send.new_empty((2 * count, *template.shape))
                work = vae.dist.all_gather_into_tensor(recv, send, group=group, async_op=True)
                pending = (work, send, recv, base, valid)
        finally:
            if pending is not None:
                finish(pending)
        return result

    return run
