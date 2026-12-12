import torch, torch_npu, torch.distributed as dist, time, statistics, os

r = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(r)
torch.npu.config.allow_internal_format = True
dist.init_process_group("hccl")
torch.manual_seed(101 + r)


@torch.inference_mode()
def bench(m, k):
    x = torch.randn(m, k, device="npu", dtype=torch.bfloat16)
    w = torch_npu.npu_format_cast(
        torch.randn(5376, k, device="npu", dtype=torch.bfloat16), 29
    )

    def call(ch):
        if ch == 1:
            y = torch.nn.functional.linear(x, w)
            dist.all_reduce(y)
            return y
        out = x.new_empty((m, 5376))
        works = []
        size = ((m + ch * 256 - 1) // (ch * 256)) * 256
        for xx, yy in zip(x.split(size), out.split(size)):
            torch.mm(xx, w.t(), out=yy)
            works.append(dist.all_reduce(yy, async_op=True))
        for work in works:
            work.wait()
        return out

    ref = call(1)
    for ch in [1, 2, 3, 4, 6, 8, 1]:
        for i in range(3):
            y = call(ch)
        diff = (y != ref).sum().item()
        ts = []
        for i in range(5):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            for j in range(6):
                y = call(ch)
            torch.npu.synchronize()
            ts.append((time.perf_counter() - start) * 1000 / 6)
        if not r:
            print("BENCH", m, k, ch, diff, round(statistics.median(ts), 4), flush=True)


for m in (16528, 33040):
    for k in (3584, 7168):
        bench(m, k)
dist.destroy_process_group()
