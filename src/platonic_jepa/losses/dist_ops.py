"""Global-batch collectives adapted from SADL 45dc31a, src/engine.py (MIT).

Each DDP rank differentiates the same unscaled global loss. The gather's
backward sums all replicas, then DDP averages parameter gradients once.
The padded rows used for transport never enter the regularizer.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


class _GatherPadded(torch.autograd.Function):
    """SUM adjoint of a replicated gather. DDP owns the only averaging step."""

    @staticmethod
    def forward(ctx, x):
        gathered = [torch.empty_like(x) for _ in range(world_size())]
        dist.all_gather(gathered, x.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad):
        chunks = grad.chunk(world_size(), dim=0)
        if dist.get_backend() == "nccl":
            local = torch.empty_like(chunks[0])
            dist.reduce_scatter_tensor(local, grad.contiguous(), op=dist.ReduceOp.SUM)
            return local
        # Gloo support for reduce_scatter varies across supported PyTorch releases.
        summed = grad.contiguous().clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM)
        return summed.chunk(world_size(), dim=0)[dist.get_rank()]


def all_gather_with_grad(value: torch.Tensor) -> torch.Tensor:
    """Gather real rows in rank order, including uneven and empty shards."""
    if world_size() == 1:
        return value
    # Use upstream gather_rows' count exchange. The local sampler has no
    # STEP_LAYOUT cache and its final shards need not have the same size.
    count = torch.tensor([len(value)], device=value.device, dtype=torch.long)
    counts = [torch.zeros_like(count) for _ in range(world_size())]
    dist.all_gather(counts, count)
    sizes = [int(n.item()) for n in counts]
    maximum = max(sizes)
    if maximum == 0:
        return value
    padding = value.new_zeros((maximum - len(value),) + value.shape[1:])
    padded = torch.cat((value, padding))
    gathered = _GatherPadded.apply(padded).chunk(world_size(), dim=0)
    return torch.cat([v[:n] for v, n in zip(gathered, sizes)])


@torch.no_grad()
def all_gather_nograd(x: torch.Tensor) -> torch.Tensor:
    return all_gather_with_grad(x.detach())
