"""Optional placement for the frozen TP2 MiniMax image service."""
import struct

import torch


def _fp32_hint_key(t_key):
    return tuple(struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in t_key)


def unanimous(hit, device):
    from vllm.distributed import get_tp_group
    vote = torch.tensor([int(hit)], device=device, dtype=torch.int32)
    return int(get_tp_group().all_reduce(vote).item()) == 2


class StepTable:
    """Project the real time embedding once per distinct input and weight state.

    Only AdaLN rows are cached. Each entry covers the whole stack, so a
    single TP vote suffices. Never reuse image activations between requests.
    """
    def __init__(self, layers, cache, digest, vote=unanimous):
        self.layers = layers
        self.cache, self.digest, self.vote = cache, digest, vote
        self.entries = {}
        self.warm = {}  # No retained device parameters, including during prefill.
        self.released_bytes = 0
        self.hits = self.misses = 0
        self.current = self.embedding = self.signature = None
        self.used = 0
        self.fast_steps = {}
        self._step_hint = None
        self._prefilled_signature = None
        # Versioned CPU masters also work when vLLM loaded inference tensors.
        with torch.inference_mode(False), torch.no_grad():
            for layer in layers.values():
                # Keep only names across replacements. A named_parameters iterator
                # can retain the parameters it has visited until it is exhausted.
                for key in tuple(k for k, _ in layer.named_parameters()):
                    old = getattr(layer, key)
                    host = old.detach().to("cpu", copy=True)
                    setattr(layer, key, torch.nn.Parameter(host, requires_grad=False))
                    if old.device.type == "npu":
                        self.released_bytes += old.nbytes
                    del old

    def set_step_hint(self, t_key):
        self._step_hint = None if t_key is None else _fp32_hint_key(t_key)

    def prepare(self, embedding):
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("H3 AdaLN placement requires frozen eager inference")
        self.current = self.embedding = None
        signature = tuple(self.cache._signature(m) for m in self.layers.values())
        if signature != self.signature or (self._prefilled_signature is not None
                                           and signature != self._prefilled_signature):
            self.entries.clear()
            self.fast_steps.clear()
            self._prefilled_signature = None
            self.used = 0
            self.signature = signature
        hint = self._step_hint
        if (self._prefilled_signature is not None and hint is not None
                and embedding.ndim == 2 and len(embedding) == len(hint)):
            fast_key = (hint, str(embedding.device))
            if fast_key in self.fast_steps:
                self.hits += 1
                self.embedding, self.current = embedding, self.fast_steps[fast_key]
                return
        settings = self.cache._numerical_settings(embedding.device.type)
        key = (self.digest(embedding), embedding.device, settings)
        rows = self.entries.get(key)
        # Native AdaLN flattens the batch and modality axes with view().
        # Materialize contiguous rows only if every exact single-row key hits.
        if rows is None and embedding.ndim == 2 and len(embedding) > 1:
            singles = [self.entries.get((self.digest(row), embedding.device, settings))
                       for row in embedding.split(1)]
            if all(entry is not None for entry in singles):
                rows = {name: torch.cat([entry[name] for entry in singles], dim=0)
                        for name in self.layers}
        if self.vote(rows is not None, embedding.device):
            self.hits += 1
        else:
            self.misses += 1
            x = torch.nn.functional.silu(embedding).to(torch.bfloat16)
            rows = {}
            for name, layer in self.layers.items():
                tensors = {k: p.to(embedding.device) for k, p in layer.named_parameters()}
                y, _ = torch.func.functional_call(layer, tensors, (x,), strict=True)
                rows[name] = y.detach().clone()
                del tensors
            size = sum(v.nbytes for v in rows.values())
            if key in self.entries:
                self.used -= sum(v.nbytes for v in self.entries.pop(key).values())
            if self.used + size <= self.cache.max_bytes:
                self.entries[key] = rows
                self.used += size
        self.embedding, self.current = embedding, rows

    def project(self, name, module, embedding, compute):
        if embedding is not self.embedding or module is not self.layers[name]:
            raise RuntimeError("unexpected H3 AdaLN caller or embedding")
        return self.current[name]

    def prefill(self, embed, sigmas, device):
        # Startup dummy requests can contain references and use only a
        # prefix of the real grid. Pure text requests have one unique t.
        self.set_step_hint(None)
        for sigma in sigmas[:-1]:
            step = torch.tensor([1.0 - sigma], dtype=torch.float32, device=device)
            self.prepare(embed(step))
            self.fast_steps[(_fp32_hint_key((1.0 - sigma,)), str(device))] = self.current
        self._prefilled_signature = self.signature
        self.current = self.embedding = None

    def finish(self):
        self.current = self.embedding = None
        if self.released_bytes:
            size, self.released_bytes = self.released_bytes, 0
            torch.npu.synchronize()
            torch.npu.empty_cache()
            print(f"[H3] AdaLN released {size / 2**30:.4f} GiB/rank", flush=True)
        print(f"[H3] AdaLN steps hit={self.hits} miss={self.misses} table={self.used / 2**20:.2f} MiB",
              flush=True)


def install_table(model):
    from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest
    cache = model.adaln_cache
    projections = [block.adaln_proj for block in model.blocks] + [model.final_layer.adaln_proj]
    layers = {p._cache_name: p.linear for p in projections}
    if (len(layers) != 51 or not cache.max_bytes or cache.offload_weights
            or any(p._adaln_cache is not cache for p in projections)
            or any(cache._has_forward_hooks(m) or hasattr(m, "lora_a_stacked")
                   or set(dict(m.named_parameters())) != {"weight", "bias"}
                   or list(m.buffers())
                   or m.weight.dtype != torch.bfloat16 or m.weight.device.type != "npu"
                   for m in layers.values())):
        raise RuntimeError("unsupported MiniMax H3 AdaLN layout")
    cache.clear()
    table = StepTable(layers, cache, tensor_digest)
    cache.prepare, cache.project = table.prepare, table.project
    return table


class LocalProjection(torch.nn.Module):
    """Materialize both output slices or preserve the two TP reduction terms."""
    def __init__(self, layer, gather, row=False):
        super().__init__()
        self.row = row
        self.register_buffer("weight", gather(layer.weight.detach().contiguous(), dim=0))
        bias = layer.bias.detach()
        self.register_buffer("bias", bias if row else gather(bias.contiguous(), dim=0))

    def forward(self, x):
        linear = torch.nn.functional.linear
        if not self.row:
            if self.weight.dtype == torch.bfloat16:
                # Changing the output width changes NPU BF16 tiling for some
                # text lengths. Preserve each original half-width operation.
                w0, w1 = self.weight.chunk(2)
                b0, b1 = self.bias.chunk(2)
                return torch.cat((linear(x, w0, b0), linear(x, w1, b1)), dim=-1), None
            return linear(x, self.weight, self.bias), None
        x0, x1 = x.chunk(2, dim=-1)
        w0, w1 = self.weight.chunk(2)
        # Only rank 0 adds the bias in the original RowParallelLinear.
        return linear(x0.contiguous(), w0, self.bias) + linear(x1.contiguous(), w1), None


def replicate_small(model):
    from vllm.distributed import get_tp_group
    tp = get_tp_group()
    plans = [(model, "video_patch_proj", False), (model, "condition_proj", False),
             (model.time_embedder, "proj_in", False), (model.time_embedder, "proj_out", True)]
    extra = 0
    for owner, name, row in plans:
        layer = getattr(owner, name)
        if (tp.world_size != 2 or layer.tp_size != 2 or layer.skip_bias_add or not layer.return_bias
                or layer.bias is None or hasattr(layer, "lora_a_stacked")
                or (row and (layer.input_is_parallel or not layer.reduce_results))
                or (not row and not layer.gather_output)):
            raise RuntimeError(f"unsupported TP2 projection {name}")
        local = LocalProjection(layer, tp.all_gather, row).eval()
        extra += local.weight.nbytes + local.bias.nbytes - layer.weight.nbytes - layer.bias.nbytes
        setattr(owner, name, local)
    print(f"[H3] replicated patch, condition and time projections, +{extra / 2**20:.3f} MiB/rank",
          flush=True)
