import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from dit_placement import StepTable
from step_fast import install_step_fast, _verify_partition


class FakeCache:
    max_bytes = 1024 * 1024 * 16
    offload_weights = False
    def _signature(self, m):
        return (id(m), tuple(p.shape for p in m.parameters()))
    def _numerical_settings(self, dev):
        return dev


class FakeModel:
    def __init__(self, hidden=16):
        self.hidden_size = hidden
        self.audio_patch_proj = None
        self.rope_calls = 0
        self.refiner_calls = 0
        self.proj_w = torch.randn(hidden, 4)
        self.txt_w = torch.randn(hidden, 8, dtype=torch.bfloat16)

    def prepare_rope_table(self, pos_ids, *, seq_len):
        self.rope_calls += 1
        return pos_ids.float().sum(dim=-1, keepdim=True) + 1.0

    def video_patch_proj(self, x):
        return x @ self.proj_w.t(), None

    def condition_proj(self, x):
        return x @ self.txt_w.t(), None

    def token_refiner(self, x, *, cu_seqlens, max_seqlen, num_requests=1):
        self.refiner_calls += 1
        return x * 1.25 + 0.5

    def time_embedder(self, ut):
        return ut.view(-1, 1).expand(-1, 4).float()

    def _embed(self, *, x, audio_x, text_embeddings_selected, unique_timesteps,
               img_pos, audio_pos, text_pos, refiner_cu_seqlens,
               refiner_max_seqlen, seq_len, device, local_span,
               num_requests=1, global_positions=None):
        x_rows = x.view(-1, x.shape[-1]).index_select(0, img_pos).to(torch.float32)
        v_emb, _ = self.video_patch_proj(x_rows)
        t_rows = text_embeddings_selected.to(device=device, dtype=torch.bfloat16)
        t_emb0, _ = self.condition_proj(t_rows)
        t_emb0 = self.token_refiner(t_emb0, cu_seqlens=refiner_cu_seqlens,
                                    max_seqlen=refiner_max_seqlen, num_requests=num_requests)
        emb = torch.zeros((seq_len, self.hidden_size), device=device, dtype=torch.bfloat16)
        emb.index_add_(0, text_pos, t_emb0.to(torch.bfloat16)[: text_pos.shape[0]])
        emb.index_add_(0, img_pos, v_emb.to(torch.bfloat16)[: img_pos.shape[0]])
        return emb, self.time_embedder(unique_timesteps)

    def forward(self, *, pdd_step=None, **kwargs):
        rope = kwargs.get("rope_table")
        if rope is None:
            rope = self.prepare_rope_table(kwargs["img_position_ids"], seq_len=kwargs["x"].shape[1])
        emb, t_emb = self._embed(
            x=kwargs["x"], audio_x=kwargs["audio_x"],
            text_embeddings_selected=kwargs["prompt_embeds"],
            unique_timesteps=kwargs["unique_timesteps"].view(-1),
            img_pos=kwargs["img_pos_info"], audio_pos=kwargs["audio_pos_info"],
            text_pos=kwargs["text_pos_info"],
            refiner_cu_seqlens=torch.tensor([0, 3, 6]),
            refiner_max_seqlen=3, seq_len=kwargs["x"].shape[1],
            device=kwargs["x"].device, local_span=(0, kwargs["x"].shape[1]),
            num_requests=2,
        )
        return emb, rope, t_emb


class StepFastTest(unittest.TestCase):
    def test_partition_validation(self):
        t = torch.tensor([0, 1, 6, 7])
        i = torch.tensor([2, 3, 4, 5, 8, 9])
        res = _verify_partition(t, i, 10)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], [(0, 2, 0, 2), (6, 8, 2, 4)])
        self.assertEqual(res[1], [(2, 6, 0, 4), (8, 10, 4, 6)])
        # Overlapping positions rejected cleanly
        self.assertIsNone(_verify_partition(torch.tensor([0, 1, 2]), torch.tensor([2, 3]), 5))

    @torch.no_grad()
    def test_zero_ulp_wave_reuse_and_zero_sync_steptable(self):
        # Build FakeModel & StepTable
        ref_model = FakeModel()
        fast_model = FakeModel()
        fast_model.proj_w = ref_model.proj_w.clone()
        fast_model.txt_w = ref_model.txt_w.clone()

        layer = torch.nn.Linear(4, 8).to(torch.bfloat16)
        # Wrap linear so functional_call returns (y, None) like vLLM linear
        class WrapLin(torch.nn.Module):
            def __init__(self, lin):
                super().__init__()
                self.weight = lin.weight
                self.bias = lin.bias
            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight, self.bias), None
        wlin = WrapLin(layer)
        digest_calls = [0]
        vote_calls = [0]
        def digest(x):
            digest_calls[0] += 1
            return x.detach().cpu().numpy().tobytes()
        def vote(hit, dev):
            vote_calls[0] += 1
            return hit
        table = StepTable({"l0": wlin}, FakeCache(), digest, vote=vote)
        sigmas = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
        table.prefill(fast_model.time_embedder, sigmas, torch.device("cpu"))
        self.assertEqual(len(table.fast_steps), 5)
        pre_digests, pre_votes = digest_calls[0], vote_calls[0]

        state = install_step_fast(fast_model, table=table)
        prompt = torch.randn(6, 8, dtype=torch.bfloat16)
        t_pos = torch.tensor([0, 1, 2, 7, 8, 9])
        i_pos = torch.tensor([3, 4, 5, 6, 10, 11, 12, 13])
        a_pos = torch.empty((0,), dtype=torch.long)
        pos_ids = torch.randint(0, 10, (1, 14, 3))
        for step in range(5):
            x = torch.randn(1, 14, 4)
            ut = torch.tensor([1.0 - sigmas[step]], dtype=torch.float32)
            kw = dict(x=x, audio_x=torch.empty((0, 4)), prompt_embeds=prompt,
                      unique_timesteps=ut, img_pos_info=i_pos, audio_pos_info=a_pos,
                      text_pos_info=t_pos, img_position_ids=pos_ids)
            r_emb, r_rope, r_t = ref_model.forward(pdd_step=step, **kw)
            f_emb, f_rope, f_t = fast_model.forward(pdd_step=step, **kw)
            table.set_step_hint((float(1.0 - sigmas[step]),))
            table.prepare(f_t)
            table.set_step_hint(None)
            self.assertTrue(torch.equal(r_emb, f_emb))
            self.assertTrue(torch.equal(r_rope, f_rope))
            self.assertTrue(torch.equal(r_t, f_t))

        # Only RoPE is reused. Every step refines text and hits the prefilled grid.
        self.assertEqual(fast_model.rope_calls, 1)
        self.assertEqual(fast_model.refiner_calls, 5)
        self.assertIsNone(state["text_embed"])
        self.assertEqual(digest_calls[0], pre_digests)
        self.assertEqual(vote_calls[0], pre_votes)
        # Wave finish wipes wave cache cleanly (zero cross-request caching)
        table.finish()
        self.assertIsNone(state["text_embed"])
        self.assertIsNone(state["rope"])
        self.assertFalse(state["active"])


    def test_dict_pos_info_activates_slice_copy(self):
        from step_fast import _pos_tensor, _verify_partition
        t_pos = torch.tensor([0, 1, 2, 7, 8, 9])
        i_pos = torch.tensor([3, 4, 5, 6, 10, 11, 12, 13])
        a_pos = torch.empty((0,), dtype=torch.long)
        self.assertIs(_pos_tensor({"position_ids": t_pos}), t_pos)
        self.assertIs(_pos_tensor(i_pos), i_pos)
        self.assertIs(_pos_tensor({"position_ids": a_pos}), a_pos)
        spans = _verify_partition(_pos_tensor({"position_ids": t_pos}), _pos_tensor({"position_ids": i_pos}), 14)
        self.assertIsNotNone(spans)
        t_spans, i_spans = spans
        self.assertEqual(t_spans, [(0, 3, 0, 3), (7, 10, 3, 6)])
        self.assertEqual(i_spans, [(3, 7, 0, 4), (10, 14, 4, 8)])

if __name__ == "__main__":
    unittest.main()
