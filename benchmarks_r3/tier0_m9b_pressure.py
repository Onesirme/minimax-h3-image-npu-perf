"""45 GiB resident pressure with the plugin-loaded M9 queue bridge."""
import os
from types import SimpleNamespace as NS

import torch
import torch_npu
from catlass_fc1 import install, load
from tier0_m9_fc1 import stats


def peaks():
    return torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved()


def measure(name, m, fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for i in range(50):
        if i == 5:
            torch.npu.synchronize()
            five = peaks()
            start.record()
        y = fn()
        if i < 49:
            del y
    end.record()
    torch.npu.synchronize()
    ms = start.elapsed_time(end)/45
    fifty = peaks()
    print(dict(m=m, op=name, ms=ms, ms300=ms*300, peak5=five, peak50=fifty), flush=True)
    return ms, five, fifty, y


@torch.no_grad()
def run(m):
    x = torch.randn(m, 5376, device='npu', dtype=torch.bfloat16)
    raw = torch.randn(14336, 5376, device='npu', dtype=x.dtype)/5376**0.5
    w = torch.nn.Parameter(torch_npu.npu_format_cast(raw, 29), requires_grad=False)
    del raw
    mlp = NS(fc1=NS(weight=w, bias=None), fc2=lambda y: (y, None),
             act_fn=lambda z: torch_npu.npu_swiglu(z, dim=-1))

    def baseline(z):
        return mlp.act_fn(torch.mm(z, w.t()))

    ref = baseline(x)
    tail = baseline(x[:257])
    before, _, bp, y = measure('mm+npu_swiglu', m, lambda: baseline(x))
    del y
    torch.npu.synchronize()
    resident = torch.npu.memory_allocated()
    assert install(mlp)
    torch.npu.synchronize()
    delta = torch.npu.memory_allocated()-resident
    print(dict(m=m, resident_delta_bytes=delta), flush=True)
    assert delta == 0
    assert torch.equal(mlp.forward(x[:257]), tail)
    assert torch.equal(mlp.forward(x), mlp._h3_fc1(x))
    print('fallback and standard/SP projection PASS', flush=True)
    after, five, fifty, y = measure('CATLASS', m, lambda: mlp.forward(x))
    metrics = stats(y, ref)
    saving = (before-after)*300
    reduction = (bp[0]-fifty[0])/2**20
    print(dict(m=m, saving_ms300=saving, peak_reduction_mib=reduction, **metrics), flush=True)
    assert metrics['cos'] >= 0.999998 and metrics['max_ulp'] <= 1, metrics
    checks = torch.stack([(mlp._h3_fc1(x).view(torch.int16) != y.view(torch.int16)).any()
                          for _ in range(20)])
    passed = 20-int(checks.sum().item())
    print(f'm={m} async_bitwise={passed}/20', flush=True)
    assert passed == 20
    assert five == fifty and reduction >= 400 and saving >= 180
    return saving


if __name__ == '__main__':
    assert os.environ['TASK_QUEUE_ENABLE'] == '1'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(903)
    assert load() is not None
    dummy = torch.empty(45 << 30, device='npu', dtype=torch.uint8)
    print('pressure_min_ms300=%.6f' % min(run(m) for m in (24832, 16640)), flush=True)
