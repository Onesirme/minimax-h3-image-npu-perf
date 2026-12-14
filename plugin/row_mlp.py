"""Sequence-parallel residuals and replicated MLP for frozen A3 TP2."""
import torch
import torch.distributed as dist


def gather_rows(x, group):
    y = x.new_empty((len(x) * 2, x.size(1)))
    dist.all_gather_into_tensor(y, x, group=group)
    return y


def scatter_project(x, weight, group):
    full = torch.mm(x, weight.t())
    local = full.new_empty((len(full) // 2, full.size(1)))
    dist.reduce_scatter_tensor(local, full, group=group)
    return local


def copy_shards(weight, rank, group):
    import torch_npu
    # HCCL exchanges plain ND rows. Keep the native NZ parameter, plus
    # only the other rank's slice in its own NZ storage.
    plain = torch_npu.npu_format_cast(weight.detach(), 2)
    both = gather_rows(plain, group).chunk(2)
    peer = torch_npu.npu_format_cast(both[1 - rank].clone(), 29)
    return (weight, peer) if rank == 0 else (peer, weight)


def local_mlp(x, up, down, act):
    # Each up shard already contains the matching [gate, value] slices.
    # Round both down projections to BF16 before the original TP sum.
    def half(i):
        hidden = act(torch.mm(x, up[i].t()))
        return torch.mm(hidden, down[i].t())
    return half(0).add_(half(1))
