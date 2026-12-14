"""Process-local, unquantized MiniMax-H3-Image optimizations."""
import functools
import itertools
import os

import torch
from torch import nn
from dual_die import pack_host, prepare_dit_layout, staged_views, tp2_tiles
from encoder_prefetch import enable_prefetch, take_if_active


class HostBlock(nn.Module):
    """Keep the original TP shard and stage only this call's tensors.

    The wrapper is inserted after all fused weight loaders have finished.
    functional_call restores the CPU parameters even if the layer throws.
    """
    def __init__(self, block):
        super().__init__()
        self.block = block
        pin = os.getenv("H3_PIN", "0") == "1"
        self.packed = pack_host(block, pin=pin) if os.getenv("H3_PACK", "1") == "1" else None

    def forward(self, hidden_states, *args, **kwargs):
        if self.packed is None:
            tensors = {
                name: t.to(device=hidden_states.device, non_blocking=False)
                for name, t in itertools.chain(self.block.named_parameters(), self.block.named_buffers())
            }
        else:
            tensors = take_if_active(self, hidden_states.device)
            if tensors is None:
                tensors = staged_views(self.packed, hidden_states.device)
        return torch.func.functional_call(self.block, tensors, (hidden_states, *args), kwargs, strict=True)


class VisionOnDemand(nn.Module):
    """Leave image-input weights on CPU until this specific module is called."""
    def __init__(self, block):
        super().__init__()
        self.block = block.to("cpu")

    def forward(self, hidden_states, *args, **kwargs):
        tensors = {name: t.to(hidden_states.device) for name, t in itertools.chain(
            self.block.named_parameters(), self.block.named_buffers())}
        return torch.func.functional_call(
            self.block, tensors, (hidden_states, *args), kwargs, strict=True)


def place_vision(vision, device):
    # Patch embedding stays on device, including the first parameter used
    # by encode_ids to check placement. Preserve all vision weight loaders.
    for name, child in vision.named_children():
        if name not in ("blocks", "deepstack_merger_list", "merger"):
            child.to(device)
    for group in (vision.blocks, vision.deepstack_merger_list):
        for i, block in enumerate(group):
            group[i] = VisionOnDemand(block).eval()
    vision.merger = VisionOnDemand(vision.merger).eval()
    size = sum(p.numel() * p.element_size() for p in vision.parameters() if p.device.type == "cpu")
    print(f"[H3] vision on demand: {size / 2**30:.3f} GiB host per rank", flush=True)


def split_encoder(encoder, count, vision_host=False):
    decoder = encoder.MiniMaxH3Qwen3VLTextDecoderLayer
    owner = encoder.MiniMaxH3Qwen3VLEncoder
    if getattr(owner, "_h3_split", False):
        return
    original_init = decoder.__init__
    original_load = owner.load_to_device
    if vision_host:
        tower = encoder.MiniMaxH3Qwen3VLVisionModel
        make_vision = tower.__init__

        @functools.wraps(make_vision)
        def init_vision(self, *args, **kwargs):
            with torch.device("cpu"):
                make_vision(self, *args, **kwargs)

        tower.__init__ = init_vision

    @functools.wraps(original_init)
    def init(block, *args, **kwargs):
        prefix = kwargs.get("prefix", "")
        idx = prefix.rsplit(".", 1)[-1]
        host = (prefix.startswith("text_encoder.text_model.layers.") and idx.isdecimal()
                and int(idx) < count)
        if host:
            # Construct directly on the host, preserving every native weight_loader.
            with torch.device("cpu"):
                original_init(block, *args, **kwargs)
        else:
            original_init(block, *args, **kwargs)
        block._h3_host = host

    @functools.wraps(original_load)
    def place(self):
        if getattr(self, "_h3_placed", False):
            return
        if not self.is_loaded or self.tp_size != 2:
            return original_load(self)
        text = self.text_model
        host_ids = [i for i, layer in enumerate(text.layers) if getattr(layer, "_h3_host", False)]
        if len(host_ids) != count:
            raise RuntimeError(f"H3 encoder layout changed: expected {count} host layers, found {len(host_ids)}")
        # Upstream's text_model.to(device) would rematerialize the whole encoder.
        if vision_host:
            place_vision(self.vision, self.device_target)
        else:
            self.vision.to(self.device_target)
        for child in text.children():
            if child is not text.layers:
                child.to(self.device_target)
        host_bytes = 0
        for i, layer in enumerate(text.layers):
            if i in host_ids:
                layer.to("cpu")
                host_bytes += sum(p.numel() * p.element_size() for p in layer.parameters())
                text.layers[i] = HostBlock(layer).eval()
            else:
                layer.to(self.device_target)
        if count and os.environ.get("H3_PREFETCH") == "1":
            enable_prefetch(text, count, self.device_target)
        self._h3_placed = True
        packed = sum(text.layers[i].packed is not None for i in host_ids)
        print(f"[H3] encoder TP2: {count} host blocks, {packed} packed, "
              f"{host_bytes / 2**30:.2f} GiB on this rank", flush=True)

    decoder.__init__ = init
    owner.load_to_device = place
    owner._h3_split = True


def row_assembler(native, blend):
    """Batch the exact upstream blend operations, never batch VAE inference."""
    @functools.wraps(native)
    def assemble(rows, y_overlap, x_overlap):
        nr, nc = len(rows), len(rows[0])
        ref = rows[0][0]
        if (nc < 3 or len(x_overlap) != nc - 1 or len(y_overlap) != nr - 1
                or any(len(row) != nc for row in rows)
                or any(tile.shape != ref.shape or tile.dtype != ref.dtype or tile.device != ref.device
                       for row in rows for tile in row)
                or any(not 0 < x < ref.shape[-1] for x in x_overlap)
                or any(not 0 < y < ref.shape[-2] for y in y_overlap)):
            return native(rows, y_overlap, x_overlap)
        th, tw = ref.shape[-2:]
        height, width = nr * th - sum(y_overlap), nc * tw - sum(x_overlap)
        result = ref.new_empty((*ref.shape[:-2], height, width))
        # Consecutive seams of equal width use one broadcast ramp. The left
        # operand MUST come from the raw row, even at four-tile intersections.
        runs = []
        start = 1
        for extent, group in itertools.groupby(x_overlap):
            stop = start + sum(1 for _ in group)
            runs.append((start, stop, extent))
            start = stop
        prev = None
        top = 0
        for i, row in enumerate(rows):
            raw = torch.stack(row)
            vertical = raw if prev is None else blend(prev, raw, y_overlap[i-1], dim=-2)
            parts = [vertical[0]]
            for start, stop, extent in runs:
                joined = blend(raw[start-1:stop-1], vertical[start:stop], extent, dim=-1)
                parts.extend(joined.unbind(0))
            keep = th - (y_overlap[i] if i < nr - 1 else 0)
            stripe = torch.cat([t[..., :keep, :tw - (x_overlap[j] if j < nc - 1 else 0)]
                                for j, t in enumerate(parts)], dim=-1)
            result[..., top:top+keep, :].copy_(stripe)
            prev, top = raw, top + keep
        return result
    return assemble


def register():
    from nfs_prefetch import install_nfs_prefetch
    install_nfs_prefetch()
    from vllm_omni.diffusion.models.minimax_h3 import encoder, image_vae

    if int(os.getenv("H3_WAVE", "1")) >= 2:
        from image_wave import register_pair
        register_pair()

    if os.getenv("H3_NZ", "0") == "1":
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
        prepare_dit_layout(MiniMaxH3ImagePipeline)
    count = int(os.getenv("H3_HOST_LAYERS", "0"))
    vision_host = os.getenv("H3_VISION_HOST") == "1"
    if count or vision_host:
        split_encoder(encoder, count, vision_host)
    chunk = int(os.getenv("H3_TILE_CHUNK", "0"))
    if chunk > 0 and not getattr(image_vae, "_h3_gather", False):
        if all(hasattr(image_vae, k) for k in ("_run_tiles", "_group_world", "dist")):
            batch = int(os.getenv("H3_TILE_BATCH", "1"))
            image_vae._run_tiles = tp2_tiles(image_vae, chunk, batch)
            image_vae._h3_gather = True
            print(f"[H3] TP2 async VAE gather, {chunk} tiles/rank, decode batch {batch}", flush=True)
    if os.getenv("H3_ROWS", "1") == "1" and not getattr(image_vae, "_h3_rows", False):
        if hasattr(image_vae, "_assemble_tiles") and hasattr(image_vae, "_blend"):
            image_vae._assemble_tiles = row_assembler(image_vae._assemble_tiles, image_vae._blend)
            image_vae._h3_rows = True
            print("[H3] VAE row assembly enabled", flush=True)
