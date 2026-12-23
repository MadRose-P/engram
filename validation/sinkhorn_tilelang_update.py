"""HBM-resident updates for contiguous 256-wide Ascend Engram row shards."""

import math

import torch
import torch.distributed as dist
from sinkhorn_tilelang_recompute import get_momentum_norm_kernel, get_recompute_step_kernel, get_writeback_kernel
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram import (
    engram_sinkhorn_finalize,
    engram_sinkhorn_momentum_update,
    engram_sinkhorn_step,
    engram_sinkhorn_step_reduce,
)

WIDTH = 256
RECIPE = (0.95, 0.001, 1e-20, 11)
WEIGHT_STEP = 0.001 * 0.18


def write_weights(weight, base, row_scale, col_scale, eps, weight_step):
    direction = engram_sinkhorn_finalize(base, row_scale, col_scale, eps, math.sqrt(WIDTH))
    result = weight.float().sub_(direction, alpha=weight_step)
    weight.copy_(result.clamp_(-448, 448))


def reconstruct(gradient, momentum, beta):
    # The official Ascend kernel uses FP32 scaled_grad followed by vaxpy.
    return gradient.float().mul_(1 - beta).add_(momentum, alpha=beta)


def update_chunked(weight, momentum, grad, chunk_rows, mode, *, group=None, global_rows=None,
                   recipe=RECIPE, weight_step=WEIGHT_STEP, phase_end=None, host_master=None,
                   reduction_probe=None):
    """Update an unpadded HBM row shard. Pass its shard group and true global row count."""
    beta, tau, eps, k = recipe
    rows = weight.size(0)
    if host_master is not None and (
        mode != "fused_prepare_writeback" or host_master.shape != weight.shape
        or host_master.dtype != torch.float32 or host_master.device.type != "cpu"
        or not host_master.is_contiguous() or not host_master.is_pinned()
    ):
        raise ValueError("expected a contiguous, pinned FP32 host master for double fusion")
    fused_writeback = mode in ("fused_writeback", "fused_prepare_writeback")
    fused_row = mode == "fused_recompute" or fused_writeback
    blocks = [slice(start, min(start + chunk_rows, rows)) for start in range(0, rows, chunk_rows)]
    recompute = mode != "chunked_writeback"

    if mode == "fused_prepare_writeback":
        lengths = torch.empty(rows, dtype=torch.float32, device=weight.device)
        if rows:
            prepare = get_momentum_norm_kernel(WIDTH, beta, get_num_vec_cores())
            prepare(grad, momentum, lengths)
    elif recompute:
        lengths = torch.empty(rows, dtype=torch.float32, device=weight.device)
        for block in blocks:
            base_block = engram_sinkhorn_momentum_update(
                grad[block].flatten(), momentum[block].flatten(), beta
            ).view(-1, WIDTH)
            lengths[block].copy_(torch.linalg.vector_norm(base_block, dim=1))
            del base_block
    else:
        base = engram_sinkhorn_momentum_update(grad.flatten(), momentum.flatten(), beta).view_as(momentum)
        lengths = torch.linalg.vector_norm(base, dim=1)

    total = lengths.sum()
    if reduction_probe is not None:
        reduction_probe(total, group)
    else:
        dist.all_reduce(total, group=group)
    if global_rows is None:
        global_rows = rows * dist.get_world_size(group)
    keep = lengths > total / global_rows * tau
    del lengths
    row_scale = keep.float()
    col_scale = torch.ones(WIDTH, dtype=torch.float32, device=weight.device)
    sums = torch.empty_like(col_scale)
    if phase_end is not None:
        phase_end()
    if fused_row:
        num_cores = get_num_vec_cores()
        fused_step = get_recompute_step_kernel(WIDTH, eps, beta, num_cores)
        row_norm = torch.empty_like(row_scale)
        partial_sums = col_scale.new_empty((num_cores, WIDTH))

    for _ in range(k // 2):
        if fused_row:
            if rows:
                fused_step(grad, momentum, row_scale, col_scale, row_norm, partial_sums)
                engram_sinkhorn_step_reduce(partial_sums, sums)
            else:
                sums.zero_()
        elif recompute:
            sums.zero_()
            block_sums = torch.empty_like(sums)
            for block in blocks:
                base_block = reconstruct(grad[block], momentum[block], beta)
                # Initialize masked row scales to zero, so masked rows contribute zero.
                _, partial = engram_sinkhorn_step(base_block, row_scale[block], col_scale, eps)
                engram_sinkhorn_step_reduce(partial, block_sums)
                sums.add_(block_sums)
                del base_block
        else:
            _, partial = engram_sinkhorn_step(base, row_scale, col_scale, eps)
            engram_sinkhorn_step_reduce(partial, sums)
        if reduction_probe is not None:
            reduction_probe(sums, group)
        else:
            dist.all_reduce(sums, group=group)
        if fused_writeback:
            # Inactive columns stay zero even through multiple iterations with tiny epsilon.
            active = sums > 0
            col_scale.div_(sums.sqrt_().add_(eps)).masked_fill_(~active, 0)
        else:
            col_scale.div_(sums.sqrt_().add_(eps))

    if phase_end is not None:
        phase_end()
    if fused_writeback:
        if rows and host_master is not None:
            # One reusable device buffer. Same-stream copies serialize reuse and
            # commit the master before the next step reads it from the CPU.
            finish = get_writeback_kernel(WIDTH, eps, beta, num_cores, True)
            staging = momentum.new_empty((min(chunk_rows, rows), WIDTH))
            for block in blocks:
                current = staging[:block.stop - block.start]
                current.copy_(host_master[block], non_blocking=True)
                finish(grad[block], momentum[block], current, row_scale[block], col_scale, -weight_step)
                weight[block].copy_(current)
                host_master[block].copy_(current, non_blocking=True)
        elif rows:
            finish = get_writeback_kernel(WIDTH, eps, beta, num_cores)
            finish(grad, momentum, weight, row_scale, col_scale, -weight_step)
        return keep

    for block in blocks:
        base_block = reconstruct(grad[block], momentum[block], beta) if recompute else base[block]
        write_weights(weight[block], base_block, row_scale[block], col_scale, eps, weight_step)
        del base_block
    return keep


@torch.no_grad()
def sinkhorn_hbm_step_(weight, momentum, grad, *, shard_group, global_rows, lr, gamma,
                      beta, tau, eps, iterations, fuse_prepare=False, chunk_rows=131_072):
    """Update local unpadded views in place. All owners participate, including empty shards."""
    if (weight.ndim != 2 or weight.shape[1] != WIDTH or weight.shape != grad.shape
            or momentum.shape != weight.shape or weight.device.type != "npu"
            or grad.device != weight.device or momentum.device != weight.device):
        raise ValueError("expected colocated [local_valid_rows, 256] NPU tensors")
    if (weight.dtype != torch.float8_e4m3fn or momentum.dtype != torch.float32 or grad.dtype != torch.bfloat16
            or not all(t.is_contiguous() for t in (weight, momentum, grad))):
        raise ValueError("expected contiguous E4M3FN weight, FP32 momentum and BF16 gradient")
    if (global_rows < max(1, weight.shape[0]) or iterations < 1 or iterations % 2 != 1
            or chunk_rows <= 0 or chunk_rows % 256 or not (0 <= beta < 1 and tau >= 0 and eps > 0)):
        raise ValueError("invalid Sinkhorn recipe, logical row count or block size")
    return update_chunked(weight, momentum, grad, chunk_rows,
                          "fused_prepare_writeback" if fuse_prepare else "fused_writeback",
                          group=shard_group, global_rows=global_rows, recipe=(beta, tau, eps, iterations),
                          weight_step=lr * gamma)
