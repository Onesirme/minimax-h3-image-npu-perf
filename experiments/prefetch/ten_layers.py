"""Offline 10-layer timing probe, independent of the competition HTTP process."""

import os, json, statistics, sys, re
from pathlib import Path
from types import SimpleNamespace
import torch, torch_npu, torch.distributed as dist
from safetensors import safe_open
from transformers import Qwen2TokenizerFast, Qwen3VLConfig
from vllm_omni.diffusion.models.minimax_h3 import encoder as enc
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import minimax_h3_image_presentation

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[2] / "plugin"))
from h3_a3 import HostBlock
from encoder_prefetch import enable_prefetch


def weights(model):
    shard = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    for name, file in sorted(shard.items(), key=lambda p: p[1]):
        if not re.match(r"model\.language_model\.(embed_tokens\.|layers\.[0-9]\.)", name):
            continue
        with safe_open(model / file, framework="pt", device="cpu") as f:
            yield name, f.get_tensor(name)


@torch.no_grad()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    from vllm.distributed import parallel_state as ps

    ps.init_distributed_environment(
        world_size=2, rank=rank, local_rank=rank, distributed_init_method="env://", backend="hccl"
    )
    ps.initialize_model_parallel(tensor_model_parallel_size=2, backend="hccl")
    device = torch.device("npu", rank)
    group = SimpleNamespace(rank_in_group=rank, world_size=2, all_reduce=dist.all_reduce)
    base = Path(os.environ.get("MODEL_PATH", "/workspace/model_weights/MiniMax-H3-Image"))
    model = base / "text_encoder"
    config = Qwen3VLConfig.from_pretrained(model, local_files_only=True).text_config

    class Subset(torch.nn.Module):
        _map_weight_name = enc.MiniMaxH3Qwen3VLEncoder._map_weight_name
        load_weights = enc.MiniMaxH3Qwen3VLEncoder.load_weights
        quant_config = None

    holder = Subset()
    text = enc.MiniMaxH3Qwen3VLTextModel(group, config, 10, dtype=torch.bfloat16).to(torch.bfloat16).eval()
    holder.text_model = text
    holder.load_weights(weights(model))
    for i, layer in enumerate(text.layers):
        text.layers[i] = HostBlock(layer).eval()
        assert text.layers[i].packed[0].is_pinned()
    tok = Qwen2TokenizerFast.from_pretrained(base / "tokenizer", local_files_only=True)
    cases = [
        json.loads(s)["text"]
        for s in (Path(os.environ.get("H3_INPUT_FILE", "prompts.jsonl"))).read_text().splitlines()
    ]
    ids = torch.nn.utils.rnn.pad_sequence(
        [minimax_h3_image_presentation(tok, prompt=s, image_token_counts=[])[0] for s in cases],
        batch_first=True,
    ).to(device)
    text.embed_tokens.to(device)
    pos = torch.arange(ids.shape[1], device=device).view(1, 1, -1).expand(3, 2, -1)
    baseline = text.forward
    enable_prefetch(text, 10, device)
    modes = [baseline, text.forward]
    assert baseline != modes[1]
    numbers = [[], []]
    for j in range(14):
        result = {}
        for i in [0, 1] if j % 2 == 0 else [1, 0]:
            inputs = text.embed_tokens(ids)
            dist.barrier()
            torch.npu.synchronize()
            a = torch.npu.Event(enable_timing=True)
            b = torch.npu.Event(enable_timing=True)
            a.record()
            result[i] = modes[i](inputs, pos)
            b.record()
            b.synchronize()
            ms = torch.tensor([a.elapsed_time(b)], device=device)
            dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            if j >= 2:
                numbers[i].append(ms.item())
        assert torch.isfinite(result[0]).all() and torch.equal(result[0], result[1])
        if not rank:
            print("PASS", j, "exact BF16", tuple(result[0].shape), flush=True)
    if not rank:
        print(
            "RESULT",
            json.dumps(
                {
                    "serial_ms": numbers[0],
                    "prefetch_ms": numbers[1],
                    "medians": list(map(statistics.median, numbers)),
                }
            ),
            flush=True,
        )
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


if __name__ == "__main__":
    from vllm.config import set_current_vllm_config, VllmConfig

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    with set_current_vllm_config(VllmConfig()):
        main()
