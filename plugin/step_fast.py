"""Wave-local 0-ULP step fast path for MiniMax-H3 DiT (M27b).

Strictly scoped to steps 0..N-1 of ONE single denoise wave (cleared on every
pdd_step == 0, on pdd_step is None, and on wave end via table.finish()):
  1. Zero-sync StepTable hint using CPU unique_timesteps (eliminates 2x NPU->CPU
     sync + SHA256 + HCCL all_reduce.item() pipeline drains per step).
  2. Wave-local static RoPE table (built once at step 0, reused steps 1..5).
  3. Wave-local text_embed (condition_proj + token_refiner do not depend on x or t;
     built once at step 0, reused steps 1..5 — 0-ULP bit-exact).
  4. Contiguous disjoint slice_copy replacing torch.zeros + 3x atomic index_add_
     when audio is empty and text_pos/img_pos partition [0, seq_len) cleanly.
ZERO cross-request caching. 100% pure BF16/FP32 bit-exact.
"""
from functools import wraps
import os
import torch


def _pos_tensor(info):
    if isinstance(info, dict):
        info = info.get("position_ids")
    return info if torch.is_tensor(info) else None


def _contiguous_spans(pos_cpu):
    """Return list of (dst_start, dst_end, src_start, src_end) for strictly increasing runs."""
    vals = pos_cpu.reshape(-1).tolist()
    if not vals:
        return []
    spans = []
    ds = prev = vals[0]
    ss = 0
    for i in range(1, len(vals)):
        v = vals[i]
        if v == prev + 1:
            prev = v
        else:
            spans.append((ds, prev + 1, ss, i))
            ds = prev = v
            ss = i
    spans.append((ds, prev + 1, ss, len(vals)))
    return spans


def _verify_partition(text_pos_cpu, img_pos_cpu, seq_len, *, allow_padding=False):
    """Validate disjoint spans and optionally return the zero-filled padding gaps."""
    if not allow_padding and text_pos_cpu.numel() + img_pos_cpu.numel() != seq_len:
        return None
    t_spans = _contiguous_spans(text_pos_cpu)
    i_spans = _contiguous_spans(img_pos_cpu)
    covered = sorted([(a, b) for a, b, _, _ in t_spans] + [(a, b) for a, b, _, _ in i_spans])
    cur = 0
    gaps = []
    for a, b in covered:
        if a < cur or b <= a or b > seq_len:
            return None
        if a > cur:
            gaps.append((cur, a))
        cur = b
    if cur < seq_len:
        gaps.append((cur, seq_len))
    if allow_padding:
        return t_spans, i_spans, gaps
    if gaps:
        return None
    return t_spans, i_spans


def _clear_state(state):
    state.update(key=None, rope=None, text_embed=None, spans=None, active=False)


def finish_wave(pipeline):
    model = getattr(pipeline, "transformer", None)
    state = getattr(model, "_h3_step_state", None)
    if state is not None:
        _clear_state(state)
    table = getattr(pipeline, "_h3_table", None)
    if table is not None:
        table.finish()


def install_step_fast(model, table=None):
    """Wrap model.forward and model._embed for wave-local 0-ULP reuse."""
    if os.getenv("H3_STEP_FAST", "1") != "1":
        return None
    if getattr(model, "_h3_step_fast_installed", False):
        return model._h3_step_state
    if not (callable(getattr(model, "forward", None)) and callable(getattr(model, "_embed", None))):
        return None

    state = {"key": None, "rope": None, "text_embed": None, "spans": None, "active": False}
    orig_forward = model.forward
    orig_embed = model._embed
    logged_packed = False

    def clear():
        _clear_state(state)

    if table is not None:
        orig_finish = table.finish
        @wraps(orig_finish)
        def finish_and_clear():
            clear()
            return orig_finish()
        table.finish = finish_and_clear

    @wraps(orig_embed)
    def fast_embed(*, x, audio_x, text_embeddings_selected, unique_timesteps,
                   img_pos, audio_pos, text_pos, refiner_cu_seqlens,
                   refiner_max_seqlen, seq_len, device, local_span,
                   num_requests=1, global_positions=None):
        if (not state["active"] or global_positions is not None
                or local_span[1] != seq_len or local_span[0] != 0
                or audio_pos.shape[0] != 0 or model.audio_patch_proj is not None):
            return orig_embed(
                x=x, audio_x=audio_x, text_embeddings_selected=text_embeddings_selected,
                unique_timesteps=unique_timesteps, img_pos=img_pos, audio_pos=audio_pos,
                text_pos=text_pos, refiner_cu_seqlens=refiner_cu_seqlens,
                refiner_max_seqlen=refiner_max_seqlen, seq_len=seq_len, device=device,
                local_span=local_span, num_requests=num_requests,
                global_positions=global_positions,
            )

        nonlocal logged_packed
        # Latent embedder (depends on x at every step)
        x_rows = x.view(-1, x.shape[-1]).index_select(0, img_pos).to(torch.float32)
        video_embed, _ = model.video_patch_proj(x_rows)

        # Text refiner is strictly invariant across steps 0..N-1 of the same wave
        # Packed image waves have a dense audio placeholder but no audio positions.
        # Keep the original per-step refiner calls for those inputs.
        packed = audio_x.shape[0] != 0
        text_bf16 = None if packed else state["text_embed"]
        if text_bf16 is None:
            text_rows = text_embeddings_selected.to(device=device, dtype=torch.bfloat16)
            te, _ = model.condition_proj(text_rows)
            te = model.token_refiner(
                te,
                cu_seqlens=refiner_cu_seqlens,
                max_seqlen=refiner_max_seqlen,
                num_requests=num_requests,
            )
            text_bf16 = te.to(torch.bfloat16)[: text_pos.shape[0]].contiguous()
            if not packed:
                state["text_embed"] = text_bf16

        spans = state["spans"]
        if spans is not None:
            t_spans, i_spans, gaps = spans
            embeddings = torch.empty((seq_len, model.hidden_size), device=device, dtype=torch.bfloat16)
            for ds, de in gaps:
                embeddings[ds:de].zero_()
            for ds, de, ss, se in t_spans:
                embeddings[ds:de].copy_(text_bf16[ss:se])
            for ds, de, ss, se in i_spans:
                embeddings[ds:de].copy_(video_embed[ss:se])
            if packed and not logged_packed:
                print(f"[H3] M44 step_fast active video_patch_proj={video_embed.dtype}", flush=True)
                logged_packed = True
        else:
            embeddings = torch.zeros((seq_len, model.hidden_size), device=device, dtype=torch.bfloat16)
            embeddings.index_add_(0, text_pos, text_bf16)
            embeddings.index_add_(0, img_pos, video_embed[: img_pos.shape[0]].bfloat16())

        t_emb = model.time_embedder(unique_timesteps)
        return embeddings, t_emb

    @wraps(orig_forward)
    def fast_forward(*, pdd_step=None, **kwargs):
        try:
            return run_step(pdd_step, kwargs)
        except BaseException:
            clear()
            raise

    def run_step(pdd_step, kwargs):
        if pdd_step is None or pdd_step == 0:
            clear()

        prompt_embeds = kwargs.get("prompt_embeds")
        img_pos_info = kwargs.get("img_pos_info")
        text_pos_info = kwargs.get("text_pos_info")
        audio_pos_info = kwargs.get("audio_pos_info")
        x = kwargs.get("x")
        img_position_ids = kwargs.get("img_position_ids")
        ref_kv = kwargs.get("reference_kv_state")

        can_cache = (
            pdd_step is not None
            and ref_kv is None
            and prompt_embeds is not None
            and x is not None and x.dim() == 3 and x.shape[0] == 1
            and img_pos_info is not None and text_pos_info is not None
            and img_position_ids is not None
        )
        if can_cache:
            seq_len = int(x.shape[1])
            wave_key = (id(prompt_embeds), tuple(prompt_embeds.shape), seq_len)
            if state["key"] != wave_key:
                clear()
                state["key"] = wave_key
                # Verify disjoint partition on CPU once at step 0 (zero NPU sync)
                t_ten = _pos_tensor(text_pos_info)
                i_ten = _pos_tensor(img_pos_info)
                a_ten = _pos_tensor(audio_pos_info)
                t_cpu = t_ten.detach().cpu() if t_ten is not None else None
                i_cpu = i_ten.detach().cpu() if i_ten is not None else None
                a_empty = a_ten is None or a_ten.numel() == 0
                if a_empty and t_cpu is not None and i_cpu is not None:
                    state["spans"] = _verify_partition(t_cpu, i_cpu, seq_len, allow_padding=True)
            state["active"] = True
            if kwargs.get("rope_table") is None:
                if state["rope"] is None and hasattr(model, "prepare_rope_table"):
                    state["rope"] = model.prepare_rope_table(img_position_ids, seq_len=seq_len)
                if state["rope"] is not None:
                    kwargs["rope_table"] = state["rope"]
        else:
            clear()

        # Zero-sync StepTable hint: respect caller-supplied hint (e.g. denoise_pair)
        # or extract from CPU unique_timesteps if available.
        t_hint_set = False
        if table is not None and hasattr(table, "set_step_hint") and getattr(table, "_step_hint", None) is None:
            ut = kwargs.get("unique_timesteps")
            if torch.is_tensor(ut) and ut.device.type == "cpu":
                t_key = tuple(round(float(v), 7) for v in ut.reshape(-1).tolist())
                table.set_step_hint(t_key)
                t_hint_set = True

        try:
            return orig_forward(pdd_step=pdd_step, **kwargs)
        finally:
            if t_hint_set:
                table.set_step_hint(None)
            if pdd_step is None:
                clear()

    model._embed = fast_embed
    model.forward = fast_forward
    model._h3_step_fast_installed = True
    model._h3_step_state = state
    return state
