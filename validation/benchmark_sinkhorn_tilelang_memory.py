"""Explore HBM-only workspace reductions for the official Ascend Sinkhorn kernels.

Run under torchrun with the pinned DeepSeek TileKernels checkout on PYTHONPATH.
A timed update starts and ends on the NPU and includes the HCCL collectives.
"""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
import tilelang

from benchmark_sinkhorn_tilelang import seeds, update
from sinkhorn_tilelang_recompute import get_recompute_step_kernel
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram import (
    engram_sinkhorn_finalize,
    engram_sinkhorn_momentum_update,
    engram_sinkhorn_step,
    engram_sinkhorn_step_reduce,
)

WIDTH = 256
RECIPE = (0.95, 0.001, 1e-20, 11)
MODES = ("baseline", "chunked_writeback", "recompute", "fused_recompute")
WEIGHT_STEP = 0.001 * 0.18


def write_weights(weight, base, row_scale, col_scale, eps):
    direction = engram_sinkhorn_finalize(base, row_scale, col_scale, eps, math.sqrt(WIDTH))
    result = weight.float().sub_(direction, alpha=WEIGHT_STEP)
    weight.copy_(result.clamp_(-448, 448))


def reconstruct(gradient, momentum, beta):
    # The official Ascend kernel uses FP32 scaled_grad followed by vaxpy.
    return gradient.float().mul_(1 - beta).add_(momentum, alpha=beta)


def update_chunked(weight, momentum, grad, chunk_rows, mode):
    beta, tau, eps, k = RECIPE
    rows = weight.size(0)
    blocks = [slice(start, min(start + chunk_rows, rows)) for start in range(0, rows, chunk_rows)]
    recompute = mode != "chunked_writeback"

    if recompute:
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
    dist.all_reduce(total)
    keep = lengths > total / (rows * dist.get_world_size()) * tau
    del lengths
    row_scale = keep.float()
    col_scale = torch.ones(WIDTH, dtype=torch.float32, device=weight.device)
    sums = torch.empty_like(col_scale)
    if mode == "fused_recompute":
        num_cores = get_num_vec_cores()
        fused_step = get_recompute_step_kernel(WIDTH, eps, beta, num_cores)
        row_norm = torch.empty_like(row_scale)
        partial_sums = col_scale.new_empty((num_cores, WIDTH))

    for _ in range(k // 2):
        if mode == "fused_recompute":
            fused_step(grad, momentum, row_scale, col_scale, row_norm, partial_sums)
            engram_sinkhorn_step_reduce(partial_sums, sums)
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
        dist.all_reduce(sums)
        col_scale.div_(sums.sqrt_().add_(eps))

    for block in blocks:
        base_block = reconstruct(grad[block], momentum[block], beta) if recompute else base[block]
        write_weights(weight[block], base_block, row_scale[block], col_scale, eps)
        del base_block
    return keep


def step(mode, weights, chunk_rows):
    if mode == "baseline":
        return update(*weights, RECIPE)
    return update_chunked(*weights, chunk_rows, mode)


def inputs(rows, rank):
    host = seeds(rows, rank)
    host[2] = host[2].to(torch.bfloat16)
    # Cover both active and masked rows without replacing the dense workload.
    host[1][::313].zero_()
    host[2][::313].zero_()
    return host


def measure(mode, chunk_rows, host, device, warmup, repeats):
    weights = tuple(value.to(device) for value in host)
    samples = []
    peaks = []
    for iteration in range(warmup + repeats):
        weights[0].copy_(host[0])
        weights[1].copy_(host[1])
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        resident_bytes = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        step(mode, weights, chunk_rows)
        torch.npu.synchronize()
        elapsed_ns = time.perf_counter_ns() - start
        if iteration >= warmup:
            samples.append(elapsed_ns)
            peaks.append(torch.npu.max_memory_allocated())

    summary = torch.tensor(samples + [resident_bytes, max(peaks)], device=device)
    dist.all_reduce(summary, op=dist.ReduceOp.MAX)
    durations = [value / 1e6 for value in summary[:repeats].tolist()]
    return {
        "mode": mode,
        "chunk_rows": chunk_rows,
        "median_ms": statistics.median(durations),
        "p95_ms": sorted(durations)[math.ceil(0.95 * repeats) - 1],
        "raw_ms": durations,
        "resident_bytes": summary[-2].item(),
        "peak_allocated_bytes": summary[-1].item(),
    }


def compare(mode, chunk_rows, host, reference, device):
    weight, momentum, grad = (x.to(device) for x in host)
    keep = step(mode, (weight, momentum, grad), chunk_rows)
    if reference is None:
        return (weight, momentum, keep), None
    expected_weight, expected_momentum, expected_keep = reference
    weight_bytes = weight.view(torch.uint8)
    expected_bytes = expected_weight.view(torch.uint8)
    mismatches = torch.zeros(2, dtype=torch.int64, device=device)
    max_errors = torch.zeros(2, dtype=torch.float32, device=device)
    for start in range(0, weight.size(0), 131_072):
        block = slice(start, start + 131_072)
        mismatches[0].add_((weight_bytes[block] != expected_bytes[block]).sum())
        errors = torch.stack((
            (weight[block].float() - expected_weight[block].float()).abs().max(),
            (momentum[block] - expected_momentum[block]).abs().max(),
        ))
        torch.maximum(max_errors, errors, out=max_errors)
    mismatches[1] = (keep != expected_keep).sum()
    dist.all_reduce(mismatches, op=dist.ReduceOp.SUM)
    dist.all_reduce(max_errors, op=dist.ReduceOp.MAX)
    return reference, {
        "weight_elements": weight.numel() * dist.get_world_size(),
        "weight_diff_bytes": mismatches[0].item(),
        "weight_max_abs": max_errors[0].item(),
        "mask_diff_rows": mismatches[1].item(),
        "momentum_max_abs": max_errors[1].item(),
    }


def run(args, device):
    rank = dist.get_rank()
    host = inputs(args.rows, rank)
    cases = [("baseline", None)]
    cases.extend((mode, chunk_rows) for mode in MODES[1:] for chunk_rows in args.chunk_rows)
    result = {
        "rows_per_rank": args.rows,
        "width": WIDTH,
        "ranks": dist.get_world_size(),
        "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "device": torch.npu.get_device_name(),
        "torch": str(torch.__version__),
        "torch_npu": torch_npu.__version__,
        "tilelang": tilelang.__version__,
        "recipe": RECIPE,
        "weight_dtype": "float8_e4m3fn",
        "gradient_dtype": "bfloat16",
        "momentum_dtype": "float32",
        "masked_input_every_n_rows": 313,
        "warmup": args.warmup,
        "samples": args.samples,
        "runs": [],
    }

    for mode, chunk_rows in cases:
        if rank == 0:
            print(f"Measuring {mode}, chunk_rows={chunk_rows}", flush=True)
        torch.npu.empty_cache()
        values = measure(mode, chunk_rows, host, device, args.warmup, args.samples)
        result["runs"].append(values)
        if rank == 0:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print({key: value for key, value in values.items() if key != "raw_ms"}, flush=True)

    reference = None
    for (mode, chunk_rows), values in zip(cases, result["runs"]):
        reference, comparison = compare(mode, chunk_rows, host, reference, device)
        if comparison is not None:
            values["comparison"] = comparison
            if rank == 0:
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(mode, chunk_rows, comparison, flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--chunk-rows", type=int, nargs="+", default=[131_072])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.samples, *args.chunk_rows) <= 0 or args.warmup < 1:
        parser.error("rows, chunks, warmup and samples must be positive")
    if any(rows % 256 for rows in args.chunk_rows):
        parser.error("chunk row counts must be multiples of 256 for aligned row slices")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
