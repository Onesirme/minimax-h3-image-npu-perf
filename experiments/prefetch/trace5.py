import torch, functools


def install():
    import image_wave, h3_a3
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as img
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLTextModel as text

    def event():
        e = torch.npu.Event(enable_timing=True)
        e.record()
        return e

    times = []

    def track(cls, name, label):
        fn = getattr(cls, name)

        @functools.wraps(fn)
        def call(*args, **kwargs):
            a = event()
            r = fn(*args, **kwargs)
            times.append((label, a, event()))
            return r

        setattr(cls, name, call)

    track(image_wave, "text_pair", "pair_text")
    track(text, "forward", "all_layers")
    track(h3_a3.HostBlock, "forward", "host_block")
    track(img.MiniMaxH3ImagePipeline, "_encode_text", "single_text")
    orig = img.MiniMaxH3ImagePipeline.forward

    @functools.wraps(orig)
    def forward(self, *a, **kw):
        times.clear()
        out = orig(self, *a, **kw)
        if times:
            times[-1][2].synchronize()
            group = {}
            for name, start, end in times:
                group.setdefault(name, []).append(start.elapsed_time(end))
            print(
                "[ENC_MS]",
                self._dit_rank,
                {k: round(sum(v), 3) for k, v in group.items()},
                "host_span",
                round(times[0][1].elapsed_time(times[9][2]), 3) if len(times) >= 10 else "-",
                flush=True,
            )
        return out

    img.MiniMaxH3ImagePipeline.forward = forward
