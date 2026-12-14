"""R24c compact BF16 QKV pack. Execute under the exclusive coord bench lock."""
import gc
import json
import math
import os
from types import SimpleNamespace as NS

import mindiesd
import torch
import torch_npu

import ascendc_runtime as prod
import catlass_qkv as r24

N = torch.npu
BF = torch.bfloat16
EPS = 1e-6
SHORT = (16528, 16504, 16640)
LONG = (16784, 16670, 16896)
CASES = ((SHORT,), ((16504, 16504, 16640),), (SHORT, LONG), (SHORT, SHORT, SHORT))


def emit(**kw):
    print('TIER0_TRIAL:' + json.dumps(kw), flush=True)


def rand(*shape):
    return torch.randn(shape, dtype=BF, device='npu')


def production(x, weight, qw, kw, table, requests, raw_v=False):
    packed = torch.mm(x, weight.t())
    heads, values = [], []
    offset = 0
    for n, used, pad in requests:
        sl = slice(offset, offset+n)
        q = x.new_empty((1, 28, pad, 128))
        k = torch.empty_like(q)
        v = torch.empty_like(q, dtype=torch.float16)
        assert prod.run('pack', (packed[sl], qw, kw, table[sl], q, k, v),
                        0, pad, n, used, pad, EPS)
        heads.append((q, k, v))
        if raw_v:
            # M10d V is taken directly from the BF16 projection before Laser scaling.
            original = x.new_zeros((28, pad, 128))
            original[:, :used].copy_(packed[sl, 7168:].view(n, 28, 128)[:used].transpose(0, 1))
            values.append(original.unsqueeze(0))
        offset += n
    return (heads, values) if raw_v else heads


def measure(fn):
    for _ in range(3):
        fn()
    N.synchronize()
    begin, end = N.Event(enable_timing=True), N.Event(enable_timing=True)
    begin.record()
    end.record()
    N.synchronize()
    resident = N.memory_allocated()
    N.reset_peak_memory_stats()
    for i in range(50):
        if i == 5:
            N.synchronize()
            five = N.max_memory_allocated()
            begin.record()
        fn()
    end.record()
    N.synchronize()
    return dict(ms=begin.elapsed_time(end)/45, peak5=five, peak=N.max_memory_allocated(),
                reserved=N.max_memory_reserved(), resident_delta_bytes=N.memory_allocated()-resident)


def ordered(x):
    raw = x.view(torch.int16).int()
    return torch.where(raw < 0, -32768-raw, raw)


def stats(results, refs, index):
    # Aggregate every head and every padded token in bounded FP32 chunks.
    samples = []
    for got, ref in zip(results, refs, strict=True):
        x, y = got[index], ref[index]
        assert x.dtype == y.dtype and x.shape == y.shape
        for u, v in zip(x.flatten().split(4194304), y.flatten().split(4194304)):
            d = u.float()-v.float()
            samples.append(torch.stack([d.abs().max(), (ordered(u)-ordered(v)).abs().max().float(),
                                        (d*d).sum(), u.float().square().sum(), v.float().square().sum()]))
    rows = torch.stack(samples).cpu().tolist()
    err, a, b = (math.fsum(r[i] for r in rows) for i in range(2, 5))
    cos = (a+b-err)/(2*math.sqrt(a*b))
    return dict(max_abs_diff=max(r[0] for r in rows), max_ulp=int(max(r[1] for r in rows)), cos=cos)


def race(fn, expected):
    # Enqueue all 20 projections and full bit checks before the first host read.
    failures = []
    for _ in range(20):
        heads = fn()
        bad = [(x.view(torch.int16) != y.view(torch.int16)).any()
               for got, ref in zip(heads, expected, strict=True)
               for x, y in zip(got, ref, strict=True)]
        failures.append(torch.stack(bad).any())
        del heads, bad
    return 20-int(torch.stack(failures).sum().item())


@torch.inference_mode()
def run(requests):
    b = len(requests)
    m = sum(n for n, _, _ in requests)
    x, table = rand(m, 5376), rand(m, 96)
    qw, kw = rand(128), rand(128)
    w = torch.nn.Parameter(torch_npu.npu_format_cast(rand(10752, 5376)*5376**-0.5, 29),
                           requires_grad=False)
    attn = NS(qkv_proj=NS(weight=w, bias=None), q_norm=NS(weight=qw, variance_epsilon=EPS),
              k_norm=NS(weight=kw))
    laser, raw_v = production(x, w, qw, kw, table, requests, raw_v=True)
    bf = [(q, k, v) for (q, k, _), v in zip(laser, raw_v)]
    baseline = measure(lambda: production(x, w, qw, kw, table, requests))
    N.synchronize()
    resident = N.memory_allocated()
    assert r24.install(attn)
    N.synchronize()
    delta = N.memory_allocated()-resident
    emit(B=b, M=m, requests=requests, weight_delta_bytes=delta, baseline=baseline)
    assert delta == 0, delta
    for mode, refs in ((1, laser), (0, bf)):
        def project():
            return attn._h3_qkv_pack(x, table, requests, mode)

        result = measure(project)
        outputs = project()
        metrics = {label: stats(outputs, refs, i) for i, label in enumerate('QKV')}
        before, after = baseline['ms'], result['ms']
        work = 2*m*5376*10752/1e9
        emit(B=b, M=m, v_fp16=mode, baseline_ms=before, fused_ms=after,
             baseline_tflops=work/before, fused_tflops=work/after,
             saving_ms300=(before-after)*300/b, saved_mib=(baseline['peak']-result['peak'])/2**20,
             pressure=result, **metrics)
        assert all(s['max_abs_diff'] == s['max_ulp'] == 0 and s['cos'] == 1.0 for s in metrics.values()), metrics
        assert result['resident_delta_bytes'] == 0, result
        passed = race(project, outputs)
        emit(B=b, M=m, v_fp16=mode, async_pass=passed, async_count=20)
        assert passed == 20, passed
        del outputs
        if b == 3 and mode:
            print(f'latency_ms={after:.9f}', flush=True)
    # The mock owns a projection closure that refers back to the mock.
    # Do not let its previous shape's weight be collected in the next timer.
    del attn._h3_qkv_pack


if __name__ == '__main__':
    assert os.environ['TASK_QUEUE_ENABLE'] == '1'
    N.set_device(0)
    N.config.allow_internal_format = True
    torch.manual_seed(2402)
    assert prod.load() is not None, prod._error
    assert r24.load() is not None
    emit(aic=r24.load().cores(), aiv=prod.load().aiv())
    pressure = torch.empty(45 << 30, device='npu', dtype=torch.uint8)
    for case in CASES:
        gc.collect()
        run(case)
        N.synchronize()
        N.empty_cache()
