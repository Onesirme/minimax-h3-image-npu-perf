"""TP2 transport optimizations for the Ascend MiniMax-H3-Image pipeline."""
from contextvars import ContextVar
from functools import wraps
import os

import torch

from step_fast import finish_wave
from vae_split import split_linear_decode


def pack_host(block, pin=False):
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
    if pin:
        try:
            flat = torch.empty(end, dtype=dtype, device="cpu", pin_memory=True)
        except RuntimeError as error:
            print(f"[H3] pinned allocation failed, using pageable host memory: {error}", flush=True)
            flat = torch.empty(end, dtype=dtype, device="cpu")
    else:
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
    resident = flat.to(device=device, non_blocking=(device != "cpu" and flat.is_pinned()))
    return {name: resident[start:end].view(shape) for name, start, end, shape in layout}


def ensure_layout(self):
    if not getattr(self, "_h3_nz_ready", False):
        import torch_npu
        from tp_overlap import enable_overlap
        chunks = max(1, int(os.getenv("H3_REDUCE_CHUNKS", "1")))
        sp_half = os.getenv("H3_SP_HALF") == "1"
        if chunks > 1:
            enable_overlap(self, chunks)
        if os.getenv("H3_CHAIN") == "1":
            from block_chain import install_chain
            from vllm_omni.diffusion.layers import indexed_modulation
            install_chain(self.transformer, indexed_modulation)
        laser_io = os.getenv("H3_LASER_IO") == "1"
        dit_rope = os.getenv("H3_DIT_ROPE") == "1"
        if laser_io or dit_rope:
            from dit_io import install_io
            install_io(self.transformer, laser_io, dit_rope)
        if os.getenv("H3_ADALN_HOST") == "1":
            from dit_placement import install_table
            self._h3_table = install_table(self.transformer)
            torch.npu.empty_cache()
        count = 0
        fused_fc1 = fused_qkv = cat_mm = 0
        use_qkv = (laser_io and dit_rope and os.getenv("H3_CATLASS_QKV_PACK") == "1"
                   and os.getenv("H3_QKV_PACK_FUSE") == "1" and not sp_half)
        use_out_fc2 = (os.getenv("H3_CATLASS_OUT_FC2", "0") == "1"
                       and chunks > 1 and not sp_half)
        if use_qkv:
            import catlass_qkv
        for block in self.transformer.blocks:
            packed_qkv = use_qkv and catlass_qkv.install(block.attn)
            fused_qkv += int(packed_qkv)
            fused = False
            if not sp_half and os.getenv("H3_CATLASS_FC1_SWIGLU", "0") == "1":
                from catlass_fc1 import install
                fused = install(block.mlp)
                fused_fc1 += int(fused)
            cat_out = cat_fc2 = False
            if use_out_fc2:
                from catlass_fc1 import install_mm
                cat_out = install_mm(block.attn.out_proj)
                cat_fc2 = install_mm(block.mlp.fc2)
                cat_mm += int(cat_out) + int(cat_fc2)
            if not fused and os.getenv("H3_PAD_256") == "1":
                from pad256 import wrap_fc1
                wrap_fc1(block.mlp.fc1)
            for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
                if ((fused and layer is block.mlp.fc1) or (packed_qkv and layer is block.attn.qkv_proj)
                        or (cat_out and layer is block.attn.out_proj) or (cat_fc2 and layer is block.mlp.fc2)):
                    continue
                w = layer.weight
                if (w.device.type != "npu" or w.dtype != torch.bfloat16 or w.ndim != 2
                        or torch_npu.get_npu_format(w) == 29):
                    continue
                # Retain the Parameter object and its vLLM shard metadata.
                w.data = torch_npu.npu_format_cast(w.data, 29)
                count += 1
        if os.getenv("H3_VAE_FUSION") == "1" and not torch.is_grad_enabled():
            from vae_fusion import install_vae_fusion
            install_vae_fusion(self.vae)
        if os.getenv("H3_REPLICATE") == "1":
            from dit_placement import replicate_small
            replicate_small(self.transformer)
        if getattr(self, "_h3_table", None) is not None:
            from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import minimax_h3_image_run_sigmas
            self._h3_table.prefill(self.transformer.time_embedder, minimax_h3_image_run_sigmas(self.pdd_sigmas),
                                   self.device)
        if os.getenv("H3_STEP_FAST", "1") == "1":
            from step_fast import install_step_fast
            install_step_fast(self.transformer, getattr(self, "_h3_table", None))
        self._h3_nz_ready = True
        print(f"[H3] FRACTAL_NZ: converted {count} BF16 DiT projection weights "
              f"(CATLASS FC1+SwiGLU={fused_fc1}, CATLASS QKV+Pack={fused_qkv}, CATLASS Out/FC2={cat_mm})", flush=True)


def prepare_dit_layout(pipeline):
    from shm_ring import install_shm_ring
    install_shm_ring()
    """Store only frozen DiT projection weights in Ascend's lossless blocked layout."""
    original = pipeline._denoise
    if getattr(original, "_h3_nz", False):
        return

    @wraps(original)
    def denoise(self, *args, **kwargs):
        try:
            ensure_layout(self)
            result = original(self, *args, **kwargs)
        finally:
            finish_wave(self)
        from tp_overlap import maybe_trim_reserved
        maybe_trim_reserved(getattr(self, "_dit_rank", -1), "post_denoise", limit_gib=52.0)
        from text_fusion import precapture_text_graphs
        precapture_text_graphs(self)
        return result
    denoise._h3_nz = True
    pipeline._denoise = denoise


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


wave_p2p = ContextVar('wave_p2p', default=False)
# Set only during a full-size image-wave decode.
post_owner = ContextVar("vae_post_owner", default=None)


class StitchedRGB(Exception):
    """Return final bytes before decode_latent applies its FP32 pixel transform."""


def _place_pair(packed, base, valid, even, odd):
    # HCCL needs contiguous receive buffers. Interleave into final storage
    # once each transfer has completed, omitting the padded last odd tile.
    pairs = valid // 2
    if pairs:
        dst = packed[base:base + 2 * pairs].view(pairs, 2, *packed.shape[1:])
        torch.stack((even[:pairs], odd[:pairs]), dim=1, out=dst)
    if valid % 2:
        packed[base + valid - 1].copy_(even[pairs])


class TilesSent(Exception):
    pass


def tp2_tiles(vae, chunk, batch=1):
    """Overlap one TP2 gather with the next chunk of native tile decodes."""
    native = vae._run_tiles

    def transfer(tiles, fn, group, rank, batch):
        p2p = wave_p2p.get()
        total = len(tiles)
        result = [None] * total
        pending = None
        template = None
        packed = None

        def finish(job):
            # Keep the input tensor alive through the wait. Place only views
            # into result so no second copy of the gathered pixels is needed.
            work, send, recv, base, valid = job
            work.wait()
            if packed is not None:
                if p2p:
                    _place_pair(packed, base, valid, send, recv)
                else:
                    _place_pair(packed, base, valid, *recv.chunk(2))
                return
            if p2p:
                if rank == 0:
                    result[base:base+valid:2] = send.unbind(0)
                    result[base+1:base+valid:2] = recv[:valid//2].unbind(0)
                return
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
                if (base == 0 and rank == 0 and total == 441 and chunk == batch == 32
                        and post_owner.get() is not None and post_owner.get() is getattr(fn, "__self__", None)
                        and template.shape == (1, 3, 1, 256, 256)
                        and template.device.type == "npu" and template.dtype == torch.float32):
                    packed = template.new_empty((total, *template.shape))
                send = None
                if packed is not None and len(local) == count:
                    # decode_batch returns successive split views of a batch.
                    first = local[0]
                    stride = first.numel()
                    storage = first.untyped_storage().data_ptr()
                    if all(t.is_contiguous() and t.untyped_storage().data_ptr() == storage
                           and t.storage_offset() == first.storage_offset() + i * stride
                           for i, t in enumerate(local)):
                        send = first.as_strided((count, *first.shape), (stride, *first.stride()))
                if send is None:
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
                if p2p:
                    peer = vae.dist.get_global_rank(group, 1-rank)
                    recv = None
                    if rank == 0:
                        with torch.inference_mode(False):
                            recv = torch.empty_like(send)
                        work = vae.dist.irecv(recv, src=peer, group=group)
                    else:
                        work = vae.dist.isend(send, dst=peer, group=group)
                    pending = (work, send, recv, base, valid)
                    continue
                # Some backends complete the write on a thread outside
                # inference mode. Allocate a normal destination for that write.
                with torch.inference_mode(False):
                    recv = send.new_empty((2 * count, *template.shape))
                work = vae.dist.all_gather_into_tensor(recv, send, group=group, async_op=True)
                pending = (work, send, recv, base, valid)
        finally:
            if pending is not None:
                finish(pending)
        if p2p and rank == 1:
            raise TilesSent
        if packed is not None:
            return list(packed.unbind(0))
        return result

    @wraps(native)
    def run(tiles, fn, group):
        world, rank = vae._group_world(group)
        if (world != 2 or len(tiles) < 2 or hasattr(fn, "map")
                or getattr(fn, "__name__", None) != "_decode_tile" or torch.is_grad_enabled()):
            return native(tiles, fn, group)
        # With DiT NZ disabled the pipeline does not call ensure_layout.
        if os.getenv("H3_VAE_FUSION") == "1" and os.getenv("H3_NZ") != "1" and hasattr(fn, "__self__"):
            from vae_fusion import install_vae_fusion
            install_vae_fusion(fn.__self__)
        with split_linear_decode(vae, tiles, fn, chunk, batch) as (decode, active_batch):
            return transfer(tiles, decode, group, rank, active_batch)

    return run
