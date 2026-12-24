"""One shared caller for the three placements. All paths update W/M in-place.
The Ascend C backend has no TileLang dependency. The official backend always
uses DeepSeek's original TileLang kernels and the two TileLang adapters.
"""
import math

import torch
import torch.distributed as dist

RECIPE = (0.95, 0.001, 1e-20, 11)
WIDTH = 256
WEIGHT_STEP = 0.001 * 0.18
BACKENDS = ("official", "tilelang", "ascendc")
TRANSFER_ROWS = (1, 2, 4, 8, 16, 32)


@torch.no_grad()
def update(weight, momentum, grad, *, backend, group=None, global_rows=None,
           weight_step=WEIGHT_STEP, tau=RECIPE[1], phase_end=None, before_write=None,
           transfer_rows=None):
    rows = weight.size(0)
    if (backend not in BACKENDS or weight.shape != (rows, WIDTH) or
            momentum.shape != weight.shape or grad.shape != weight.shape or
            (weight.dtype, momentum.dtype, grad.dtype) !=
            (torch.float8_e4m3fn, torch.float32, torch.bfloat16) or
            weight.device.type != "npu" or torch.npu.current_device() != weight.device.index or
            any(t.device != weight.device or not t.is_contiguous() for t in (weight, momentum, grad)) or
            rows >= 2**31 or not math.isfinite(tau) or tau < 0 or
            not math.isfinite(weight_step) or weight_step < 0):
        raise ValueError("Expected contiguous E4M3FN / FP32 / BF16 shards on current NPU, width 256")
    if global_rows is None:
        global_rows = rows * dist.get_world_size(group)
    if global_rows < max(1, rows):
        raise ValueError("Pass the true global row count for uneven/empty shards")
    if before_write is not None and backend != "official":
        raise ValueError("Only the official finalize materializes a direction")
    beta, _, eps, k = RECIPE
    official = backend == "official"
    native = backend == "ascendc"
    if transfer_rows is not None and (official or transfer_rows not in TRANSFER_ROWS):
        raise ValueError(f"Only fused backends support transfer_rows: {TRANSFER_ROWS}")
    if native:
        from sinkhorn_ascendc import invoke, invoke_balance
        cores = torch.npu.get_device_properties(weight.device).cube_core_num * 2
    else:
        from tile_kernels.config import get_num_vec_cores
        from tile_kernels.engram import (engram_sinkhorn_momentum_update, engram_sinkhorn_step,
                                         engram_sinkhorn_step_reduce, engram_sinkhorn_finalize)
        import sinkhorn_tilelang_recompute as kernels
        cores = get_num_vec_cores()

    lengths = grad.new_empty(rows, dtype=torch.float32)
    if rows:
        if official:
            base = engram_sinkhorn_momentum_update(grad.flatten(), momentum.flatten(), beta).view_as(momentum)
            kernels.get_direction_norm_kernel(WIDTH, cores)(base, lengths)
        elif native:
            invoke(0, cores, rows, grad, momentum, None, None, lengths, None, None)
        else:
            kernels.get_momentum_norm_kernel(WIDTH, beta, cores)(grad, momentum, lengths)
    total = lengths.sum()
    dist.all_reduce(total, group=group)
    keep = lengths > total / global_rows * tau
    del lengths
    r = keep.float()
    c = r.new_ones(WIDTH)
    sums = torch.empty_like(c)
    if phase_end:
        phase_end()
    if not official:
        norms = torch.empty_like(r)
        partial = c.new_empty((cores, WIDTH))
        if not native:
            step = kernels.get_recompute_step_kernel(WIDTH, eps, beta, cores, transfer_rows or 1)
    for _ in range(k // 2):
        if not rows:
            sums.zero_()
        elif native:
            if transfer_rows is None:
                invoke(1, cores, rows, grad, momentum, r, c, norms, partial, None)
            else:
                invoke_balance(transfer_rows, cores, grad, momentum, r, c, norms, partial)
            invoke(3, cores, rows, None, None, None, sums, None, partial, None)
        else:
            if official:
                norms, partial = engram_sinkhorn_step(base, r, c, eps)
            else:
                step(grad, momentum, r, c, norms, partial)
            engram_sinkhorn_step_reduce(partial, sums)
            if official:
                del norms, partial
        dist.all_reduce(sums, group=group)
        active = sums > 0
        c.div_(sums.sqrt_().add_(eps)).masked_fill_(~active, 0)
    if not official:
        del norms, partial
    if phase_end:
        phase_end()
    if rows:
        if official:
            direction = engram_sinkhorn_finalize(base, r, c, eps, math.sqrt(WIDTH))
            del base
            if before_write:
                before_write(weight, direction, keep)
            kernels.get_direction_update_kernel(WIDTH, cores)(direction, weight, -weight_step)
        elif native:
            invoke(2, cores, rows, grad, momentum, r, c, None, None, weight, step=-weight_step)
        else:
            kernels.get_writeback_kernel(WIDTH, eps, beta, cores)(grad, momentum, weight, r, c, -weight_step)
    return keep


def refresh_lookup(host_w, mask, lookup):
    selected = mask.nonzero().flatten()
    rows = host_w.index_select(0, selected).view(torch.float8_e4m3fn).float().to(torch.bfloat16)
    lookup.index_copy_(0, selected, rows)
    return selected.numel()
