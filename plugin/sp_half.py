"TP2 sequence-parallel residuals for independent image waves."
import os
import torch
import torch.distributed as dist
from pad256 import aligned


def eligible(spans, rows):
    return (os.getenv('H3_SP_HALF', '1') == '1' and spans and len(spans) >= 2
            and rows % 2 == 0 and spans[-1][1] == rows
            and all(0 < used <= b-a and aligned(used) == aligned(b-a)
                    for a, b, used, _ in spans))


def project(x, weight):
    pad = (-len(x)) % 256
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
    return torch.mm(x, weight.t())


def attention(attn, packed, table, spans, hp):
    from ascendc_runtime import run
    from laser_io import unpack
    from mindiesd.layers import _custom_ops
    scale = attn.attention.attention.softmax_scale
    outputs = []
    for a, b, used, _ in spans:
        total = b-a
        size = aligned(total)
        q = packed.new_empty((1, 28, size, 128))
        k = torch.empty_like(q)
        v = torch.empty_like(q, dtype=torch.float16)
        args = (packed[a:b], attn.q_norm.weight, attn.k_norm.weight, table[a:b], q, k, v)
        if not run('pack', args, 0, size, total, used, size, attn.q_norm.variance_epsilon):
            raise RuntimeError('SP half requires queued QKV pack')
        _, out = _custom_ops.laser_attention(
            q, k, v, None, None, None, scale*65536, 28, 'BNSD', 1.,
            (-used) % 256 or 2**31-1, 1, hp)
        outputs.append(unpack(out, total, 64).view(total, 3584))
    return torch.cat(outputs)


class State(tuple):
    "Local residual, gate and FC2 partial sum after TP reduction."


class Half:
    def __init__(self, group):
        self.group = group
        self.rank = dist.get_rank(group)
        self.peer = dist.get_global_rank(group, 1-self.rank)
        self.comm = torch.npu.Stream()

    def exchange(self, x):
        y = torch.empty_like(x)
        ready, done = torch.npu.Event(), torch.npu.Event()
        ready.record(torch.npu.current_stream())
        with torch.npu.stream(self.comm):
            self.comm.wait_event(ready)
            ops = [dist.P2POp(dist.isend, x, self.peer, self.group),
                   dist.P2POp(dist.irecv, y, self.peer, self.group)]
            for job in dist.batch_isend_irecv(ops):
                job.wait()
            done.record(self.comm)
        return y, done

    def pair(self, x, fn):
        peer, done = self.exchange(x)
        local = fn(x)
        torch.npu.current_stream().wait_event(done)
        return local, fn(peer)

    def ordered(self, local, other):
        return torch.cat((other, local) if self.rank else (local, other))

    def reduce(self, local, other, weight, rows):
        send = project(other, weight)[:rows]
        recv, done = self.exchange(send)
        y = project(local, weight)[:rows]
        torch.npu.current_stream().wait_event(done)
        return y.add_(recv)

    def layer(self, block, x, t, idx, table, spans, ops, gate_norm, last):
        idx = idx.chunk(2)[self.rank]
        rows = len(idx)
        shift, scale, gate, shift2, scale2, gate2 = block.adaln_proj(t)
        n = block.norm1
        args = (n.weight, shift, scale, idx, n.variance_epsilon)
        if isinstance(x, State):
            x, h = gate_norm(*x, *args)
        else:
            x = x.chunk(2)[self.rank]
            h = ops.rms_norm_indexed_scale_shift(x, *args)
        attn = block.attn
        qkv = self.ordered(*self.pair(h, lambda z: project(z, attn.qkv_proj.weight)[:rows]))
        y = attention(attn, qkv, table, spans, os.getenv('H3_LASER_HP', '0') == '1')
        del qkv, h
        parts = y.chunk(2)
        branch = self.reduce(parts[self.rank], parts[1-self.rank], attn.out_proj.weight, rows)
        del parts, y
        n = block.norm2
        x, h = gate_norm(x, gate, branch, n.weight, shift2, scale2, idx, n.variance_epsilon)
        del branch
        mlp = block.mlp
        local, other = self.pair(h, lambda z: mlp.act_fn(project(z, mlp.fc1.weight)))
        branch = self.reduce(local, other, mlp.fc2.weight, rows)
        if not last:
            return State((x, gate2, branch))
        final = ops.indexed_gate(x, gate2, branch, idx)
        peer, done = self.exchange(final)
        torch.npu.current_stream().wait_event(done)
        return self.ordered(final, peer)

