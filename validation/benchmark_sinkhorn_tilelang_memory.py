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
from sinkhorn_tilelang_update import RECIPE, WIDTH, sinkhorn_hbm_step_, update_chunked

MODES = ("baseline", "chunked_writeback", "recompute", "fused_recompute")


def step(mode, weights, chunk_rows):
    if mode == "baseline":
        return update(*weights, RECIPE)
    if mode in ("fused_writeback", "fused_prepare_writeback"):
        beta, tau, eps, k = RECIPE
        return sinkhorn_hbm_step_(*weights, shard_group=dist.group.WORLD,
                                  global_rows=weights[0].size(0) * dist.get_world_size(),
                                  lr=0.001, gamma=0.18, beta=beta, tau=tau, eps=eps, iterations=k,
                                  fuse_prepare=mode == "fused_prepare_writeback", chunk_rows=chunk_rows)
    return update_chunked(*weights, chunk_rows, mode)


def inputs(rows, rank, native_bf16=False):
    host = seeds(rows, rank)
    host[2] = host[2].to(torch.bfloat16)
    if native_bf16:
        generator = torch.Generator().manual_seed(8191 + rank)
        for block in host[2].split(4096):
            block.copy_(torch.randn(block.shape, generator=generator))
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


def measure_phases(mode, chunk_rows, host, device, repeats):
    """Measure separate updates using stream events. Keep instrumentation out of the main timings."""
    weight, momentum, grad = (value.to(device) for value in host)
    samples = []
    for iteration in range(1 + repeats):
        weight.copy_(host[0])
        momentum.copy_(host[1])
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
        boundaries = iter(events)

        def mark():
            next(boundaries).record()

        mark()
        if mode == "baseline":
            update(weight, momentum, grad, RECIPE, phase_end=mark)
        else:
            update_chunked(weight, momentum, grad, chunk_rows, mode, phase_end=mark)
        mark()
        torch.npu.synchronize()
        if iteration:
            samples.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
    times = torch.tensor(samples, device=device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    phases = ("prepare_ms", "iterations_ms", "writeback_ms")
    return dict(zip(phases, times.T.tolist(), strict=True))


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
    host = inputs(args.rows, rank, args.native_bf16)
    cases = [("baseline", None)]
    cases.extend((mode, chunk_rows) for mode in args.modes for chunk_rows in args.chunk_rows)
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
        "native_bf16_values": args.native_bf16,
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
        if args.phase_samples:
            values["phases"] = measure_phases(mode, chunk_rows, host, device, args.phase_samples)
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
    parser.add_argument("--native-bf16", action="store_true", help="Use dense BF16 gradients without prior FP8 quantization")
    parser.add_argument("--modes", nargs="+", choices=(*MODES[1:], "fused_writeback", "fused_prepare_writeback"), default=MODES[1:])
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--chunk-rows", type=int, nargs="+", default=[131_072])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--phase-samples", type=int, default=0, help="Additional updates with per-phase NPU events")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.samples, *args.chunk_rows) <= 0 or args.warmup < 1 or args.phase_samples < 0:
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
