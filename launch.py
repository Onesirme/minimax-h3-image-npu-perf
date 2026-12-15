"""Offline launcher for the AtomGit A3 image. No driver reconfiguration."""
import argparse
import json
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = "/home/model_weights/MiniMax-H3-Image"


def _build_workers(builders):
    override = os.getenv("H3_BUILD_WORKERS")
    if override:
        return max(1, min(len(builders), int(override)))
    try:
        from plugin.fast_json import _effective_cpus
        cpus = _effective_cpus()
    except (ImportError, AttributeError, OSError):
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
    return max(1, min(len(builders), cpus))


def visible_count():
    import torch
    import torch_npu  # noqa: F401 - registers torch.npu
    count = torch.npu.device_count()
    # Never expand a scheduler's device mask.
    for key in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
        mask = os.environ.get(key, "").strip()
        if mask and all(x.strip().isdigit() for x in mask.split(",")):
            count = min(count, len(set(mask.split(","))))
    return count


def profile(n, host_layers):
    if n not in (1, 2, 4, 8):
        raise ValueError("expected 1, 2, 4 or 8 logical devices")
    if not 0 <= host_layers <= 50 or (n != 2 and host_layers):
        raise ValueError("H3_HOST_LAYERS requires TP2 and a value in [0,50]")
    opts = ["--num-gpus", str(n), "--tensor-parallel-size", str(n),
            "--usp", "1", "--text-encoder-tp-size", str(n)]
    if n == 1:
        # Official fallback. It needs a large host memory allocation.
        opts += ["--diffusion-offload-config",
                 '{"mode":"layer","components":["dit","text_encoder"]}']
    return opts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=os.getenv("MODEL_PATH") or DEFAULT)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=os.getenv("PORT") or None)
    p.add_argument("--devices", type=int, choices=(1, 2, 4, 8), default=os.getenv("H3_DEVICES"))
    p.add_argument("--dry-run", action="store_true", help="print command without touching NPU or weights")
    args = p.parse_args()
    os.environ["H3_RECIPE_PORT"] = "1" if args.port is None and args.host == "0.0.0.0" else "0"
    if args.port is None:
        args.port = 8000
    if not 1 <= args.port <= 65535:
        p.error("invalid port")
    available = (args.devices or 2) if args.dry_run else visible_count()
    if not available:
        p.error("no NPU available to torch.npu")
    # One A3 card exposes two logical dies. Never auto-expand past it.
    n = args.devices or min(2, available)
    if n > available:
        p.error(f"{n} requested but only {available} devices are visible")
    model = args.model_dir.absolute()
    if not args.dry_run:
        if not (model / "model_index.json").is_file():
            p.error(f"missing {model / 'model_index.json'}")
        index = json.loads((model / "model_index.json").read_text(encoding="utf-8"))
        if index.get("_class_name") != "MiniMaxH3ImagePipeline":
            p.error(f"expected a MiniMaxH3ImagePipeline checkpoint at {model}")
        if not (model / "text_encoder").is_dir():
            print("[H3] no bundled text_encoder, relying on the official local cache", file=sys.stderr)
    try:
        wave = int(os.getenv("H3_WAVE", "3" if n == 2 else "1"))
        layers = int(os.getenv("H3_HOST_LAYERS", "0"))
        chunk = int(os.getenv("H3_TILE_CHUNK", "32" if n == 2 else "0"))
        if not 0 <= chunk <= 256:
            p.error("H3_TILE_CHUNK must be in [0,256]")
        batch = int(os.getenv("H3_TILE_BATCH", "8"))
        if not 1 <= batch <= 32:
            p.error("H3_TILE_BATCH must be in [1,32]")
        if int(os.getenv("H3_POSTPROC_PACE_MS", "400")) < 0:
            p.error("H3_POSTPROC_PACE_MS must be nonnegative")
        for key in ("H3_TEXT_PEER_HBM", "H3_TEXT_ATTN_NZ",
                    "H3_M12_FA", "H3_P2P_GATE", "H3_PEER_HBM", "H3_PEER_HBM_SIO", "H3_TEXT_FUSION", "H3_VAE_GRAPH", "H3_STAGE_TIME", "H3_SHM_RING", "H3_SMART_WAIT", "H3_CATLASS_QKV_PACK", "H3_CATLASS_FC1_SWIGLU", "H3_CATLASS_OUT_FC2", "H3_SP_HALF", "H3_LASER_HP", "H3_FAST_SWIGLU", "H3_CMO_PREFETCH", "H3_FULL_WAIT", "H3_RGB_SHM", "H3_FUSED_PNG", "H3_VAE_P2P",
                    "H3_ASCENDC_GATE", "H3_ASCENDC_GATE_P2P", "H3_ASCENDC_PACK", "H3_ASCENDC_UNPACK", "H3_PAD_256",
                    "H3_PACK", "H3_PIN", "H3_NZ", "H3_LASER", "H3_PAIR_TEXT", "H3_ASCENDC",
                    "H3_PREFETCH", "H3_CHAIN", "H3_LASER_IO", "H3_DIT_ROPE", "H3_VISION_HOST",
                    "H3_QKV_PIPE", "H3_QKV_PACK_FUSE", "H3_GATE_PAD", "H3_GATE_OVERLAP", "H3_ADALN_HOST", "H3_REPLICATE",
                    "H3_VAE_SPLIT_LINEAR", "H3_VAE_FUSION", "H3_VAE_FULL_BATCH", "H3_VAE_SWIGLU",
                    "H3_FAST_JSON", "H3_DIRECT_PNG", "H3_ASYNC_POSTPROC"):
            if os.getenv(key, "1") not in ("0", "1"):
                p.error(f"{key} must be 0 or 1")
        parallel = profile(n, layers)
        os.environ["H3_VISION_HOST"] = os.getenv("H3_VISION_HOST", "0" if layers else "1") if n == 2 else "0"
        wait = int(os.getenv("H3_WAVE_WAIT_MS", os.getenv("H3_WAIT_MS", "250")))
        can_chunk = n == 2 and os.getenv("H3_NZ", "1") == "1"
        os.environ["H3_PAD_256"] = os.getenv("H3_PAD_256", "1") if can_chunk else "0"
        chunks = int(os.getenv("H3_REDUCE_CHUNKS", "12" if can_chunk else "1"))
        if chunks not in (1, 2, 3, 4, 6, 8, 12) or (chunks > 1 and not can_chunk):
            p.error("H3_REDUCE_CHUNKS must be 1,2,3,4,6,8,12, and chunking requires TP2 and H3_NZ=1")
        os.environ["H3_REDUCE_CHUNKS"] = str(chunks)
        os.environ["H3_CHAIN"] = os.getenv("H3_CHAIN", "1") if can_chunk else "0"
        if wave not in (1, 2, 3, 4, 5) or (wave >= 2 and n != 2) or not 0 <= wait <= 500:
            p.error("H3_WAVE>=2 needs TP2, H3_WAVE must be 1..5 and H3_WAVE_WAIT_MS in [0,500]")
        os.environ["H3_WAVE"] = str(wave)
        os.environ["H3_WAVE_WAIT_MS"] = str(wait)
        os.environ.setdefault("H3_PAIR_TEXT", "0")
        os.environ["H3_FAST_SWIGLU"] = os.getenv("H3_FAST_SWIGLU", "0")
        os.environ["H3_CMO_PREFETCH"] = "0"
        os.environ["H3_FUSED_PNG"] = os.getenv("H3_FUSED_PNG", "0") if n == 2 else "0"
        for key in ("H3_FULL_WAIT", "H3_RGB_SHM", "H3_VAE_P2P"):
            os.environ[key] = os.getenv(key, "1") if n == 2 else "0"
        if wave >= 2:
            parallel += ["--max-num-seqs", str(wave), "--request-batch-max-wait-ms", str(wait)]
    except ValueError as error:
        p.error(str(error))
    os.environ["H3_HOST_LAYERS"] = str(layers)
    for key in ("H3_ASCENDC", "H3_NZ", "H3_PIN", "H3_LASER", "H3_PREFETCH"):
        os.environ[key] = os.getenv(key, "1") if n == 2 else "0"
    for op, default in (("GATE", "0"), ("GATE_P2P", "1"), ("PACK", "1"), ("UNPACK", "0")):
        key = "H3_ASCENDC_" + op
        os.environ[key] = os.getenv(key, default) if os.environ["H3_ASCENDC"] == "1" else "0"
    print(f"[H3] ascendc gate={os.environ['H3_ASCENDC_GATE']} gate_p2p={os.environ['H3_ASCENDC_GATE_P2P']} pack={os.environ['H3_ASCENDC_PACK']} "
          f"unpack={os.environ['H3_ASCENDC_UNPACK']} pad256={os.environ['H3_PAD_256']}", flush=True)
    if os.environ["H3_LASER"] == "1":
        os.environ.setdefault("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    use_laser = (can_chunk and os.environ["H3_LASER"] == "1"
                 and os.getenv("MINDIE_SD_FA_TYPE") == "ascend_laser_attention")
    os.environ["H3_LASER_IO"] = os.getenv("H3_LASER_IO", "1") if use_laser else "0"
    os.environ["H3_DIT_ROPE"] = os.getenv("H3_DIT_ROPE", "1") if can_chunk else "0"
    for key, dependency in (("H3_QKV_PIPE", "H3_DIT_ROPE"), ("H3_GATE_PAD", "H3_CHAIN")):
        os.environ[key] = os.getenv(key, "1") if os.environ[dependency] == "1" else "0"
    fuse = use_laser and os.environ["H3_QKV_PIPE"] == os.environ["H3_DIT_ROPE"] == "1"
    os.environ["H3_QKV_PACK_FUSE"] = os.getenv("H3_QKV_PACK_FUSE", "1") if fuse else "0"
    sp = (wave >= 2 and os.environ["H3_CHAIN"] == os.environ["H3_QKV_PACK_FUSE"] == "1"
          and os.environ["H3_ASCENDC_PACK"] == "1")
    os.environ["H3_SP_HALF"] = os.getenv("H3_SP_HALF", "0") if sp else "0"
    os.environ["H3_CATLASS_FC1_SWIGLU"] = os.getenv("H3_CATLASS_FC1_SWIGLU", "1") if n == 2 else "0"
    os.environ["H3_CATLASS_OUT_FC2"] = os.getenv("H3_CATLASS_OUT_FC2", "1") if n == 2 else "0"
    qkv = n == 2 and os.environ["H3_ASCENDC_PACK"] == os.environ["H3_LASER"] == "1"
    os.environ["H3_CATLASS_QKV_PACK"] = os.getenv("H3_CATLASS_QKV_PACK", "1") if qkv else "0"
    os.environ.setdefault("H3_LASER_HP", "0")
    os.environ["H3_GATE_OVERLAP"] = (
        os.getenv("H3_GATE_OVERLAP", "1")
        if n == 2 and chunks >= 2 and os.environ["H3_GATE_PAD"] == "1"
        and os.environ["H3_CHAIN"] == "1" else "0"
    )
    os.environ["H3_P2P_GATE"] = (
        os.getenv("H3_P2P_GATE", "1")
        if os.environ["H3_GATE_OVERLAP"] == "1" else "0"
    )
    os.environ["H3_PEER_HBM"] = (
        os.getenv("H3_PEER_HBM", "1")
        if os.environ["H3_P2P_GATE"] == "1" and os.environ["H3_ASCENDC_GATE_P2P"] == "1" else "0"
    )
    os.environ["H3_TILE_CHUNK"] = str(chunk if n == 2 else 0)
    os.environ["H3_ADALN_HOST"] = os.getenv("H3_ADALN_HOST", "1") if can_chunk else "0"
    os.environ["H3_REPLICATE"] = os.getenv("H3_REPLICATE", "0") if wave == 1 and can_chunk else "0"
    os.environ["H3_TILE_BATCH"] = str(min(batch, chunk) if n == 2 and chunk else 1)
    os.environ["H3_VAE_SPLIT_LINEAR"] = os.getenv("H3_VAE_SPLIT_LINEAR", "1") if n == 2 else "0"
    fusion_default = "1" if os.getenv("H3_VAE_SPLIT_LINEAR", "1") == "1" else "0"
    os.environ["H3_VAE_FUSION"] = os.getenv("H3_VAE_FUSION", fusion_default) if n == 2 else "0"
    os.environ["H3_VAE_FULL_BATCH"] = (os.getenv("H3_VAE_FULL_BATCH", "1")
                                       if os.environ["H3_VAE_FUSION"] == "1" else "0")
    for key in ("H3_FAST_JSON", "H3_DIRECT_PNG", "H3_ASYNC_POSTPROC"):
        os.environ[key] = os.getenv(key, "1") if n == 2 else "0"
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "plugin"), os.getenv("PYTHONPATH"))))
    if os.getenv("VLLM_PLUGINS") is not None:
        os.environ["VLLM_PLUGINS"] = ",".join(filter(None, (os.environ["VLLM_PLUGINS"], "h3_a3")))
    names = list(dict.fromkeys((str(model), "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image",
                                "MiniMax/MiniMax-H3-Image", DEFAULT,
                                "/workspace/model_weights/MiniMax-H3-Image")))
    entry = "plugin/direct_png.py" if os.environ["H3_DIRECT_PNG"] == "1" else "serve.py"
    cmd = [sys.executable, str(ROOT / entry), "serve", str(model), "--omni",
           "--served-model-name", *names, "--host", args.host, "--port", str(args.port),
           "--middleware", "h3_alias.ImageModelAlias",
           "--enforce-eager", "--disable-multithread-weight-load",
           "--init-timeout", "3600", "--stage-init-timeout", "3600", *parallel]
    print(f"[H3] logical devices={n}, wave={wave}, host layers/rank={layers}, row fusion={os.getenv('H3_ROWS','1')}, "
          f"pack={os.getenv('H3_PACK', '1')}, VAE tiles/rank/chunk={os.environ['H3_TILE_CHUNK']}",
          flush=True)
    if n == 1:
        print("[H3] single-device DLO needs host RAM for both components (~124 GiB plus overhead)",
              file=sys.stderr)
    print(f"[H3] pin={os.environ['H3_PIN']} NZ={os.environ['H3_NZ']} "
          f"FA={os.environ.get('MINDIE_SD_FA_TYPE', 'native')}", flush=True)
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        if os.environ["H3_DIRECT_PNG"] == os.environ["H3_FUSED_PNG"] == "1":
            from plugin.direct_png import _library
            if _library() is None:
                os.environ["H3_FUSED_PNG"] = "0"
                print("[H3] pack_rgb unavailable, using direct_png", flush=True)
        builders = []
        if os.environ["H3_ASCENDC"] == "1":
            from plugin.ascendc_runtime import load
            builders.append(load)
            if os.environ["H3_VAE_FULL_BATCH"] == "1" and os.getenv("H3_VAE_RMS_NORM", "1") == "1":
                from plugin.vae_ascendc import load as load_vae
                builders.append(load_vae)
        if os.getenv("H3_CATLASS_FC1_SWIGLU", "0") == "1" or os.getenv("H3_CATLASS_OUT_FC2", "0") == "1":
            from plugin.catlass_fc1 import load as load_fc1
            builders.append(load_fc1)
        if os.environ["H3_CATLASS_QKV_PACK"] == "1":
            from plugin.catlass_qkv import load as load_qkv
            builders.append(load_qkv)
        if os.getenv("H3_M12_FA", "0") == "1":
            from plugin.catlass_fa import load as load_fa
            builders.append(load_fa)
        if len(builders) > 1:
            from concurrent.futures import ThreadPoolExecutor
            build_workers = _build_workers(builders)
            with ThreadPoolExecutor(max_workers=build_workers) as pool:
                for fut in [pool.submit(fn, build=True) for fn in builders]:
                    fut.result()
        elif builders:
            builders[0](build=True)
        os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
