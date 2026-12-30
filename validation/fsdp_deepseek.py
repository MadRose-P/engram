"""Benchmark-only adapter: upstream DeepSeek kernels with the same VP loop as the fork."""
import torch
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.sinkhorn_momentum._balance import _balance
import sinkhorn_tilelang_recompute as adapters
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram import (engram_sinkhorn_momentum_update, engram_sinkhorn_step,
                                engram_sinkhorn_step_reduce, engram_sinkhorn_finalize)

@registry.register_op("sinkhorn_momentum", "tilelang", devices=("npu",))
def deepseek(weight, momentum, grad, step, global_rows, group):
    cores = get_num_vec_cores()
    lengths = momentum.new_empty(len(grad))
    if len(grad):
        base = engram_sinkhorn_momentum_update(grad.flatten(), momentum.flatten(), 0.95).view_as(momentum)
        adapters.get_direction_norm_kernel(256, cores)(base, lengths)

    def update_rows(rows, cols):
        _, partial = engram_sinkhorn_step(base, rows, cols, 1.e-20)
        sums = torch.empty_like(cols)
        engram_sinkhorn_step_reduce(partial, sums)
        return sums

    rows, cols, keep = _balance(lengths, global_rows, group, update_rows)
    if len(grad):
        direction = engram_sinkhorn_finalize(base, rows, cols, 1.e-20, 16.)
        adapters.get_direction_update_kernel(256, cores)(direction, weight, -step)
    return keep
