"""Historical numerical oracle, not the review timing baseline.

For the optimized official adapter see sinkhorn_update.update(backend="official")
and benchmark_sinkhorn_backends.py. This oracle deliberately retains explicit
masking and eager FP8 writeback for independent regression checks.

Add the DeepSeek TileKernels checkout to PYTHONPATH. The four device kernels are
used without changes. Threshold, HCCL collectives and FP8 writeback are caller code.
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
from tile_kernels.engram import (
    engram_sinkhorn_finalize,
    engram_sinkhorn_momentum_update,
    engram_sinkhorn_step,
    engram_sinkhorn_step_reduce,
)
from tile_kernels.torch.engram import (
    engram_sinkhorn_finalize_ref,
    engram_sinkhorn_momentum_update_ref,
    engram_sinkhorn_step_ref,
)


def update(weight, momentum, grad, recipe, reference=False, *, group=None, global_rows=None,
           weight_step=0.001 * 0.18, guard_zero_cols=False, phase_end=None, before_cast=None):
    beta, tau, eps, k = recipe
    prepare = engram_sinkhorn_momentum_update_ref if reference else engram_sinkhorn_momentum_update
    finish = engram_sinkhorn_finalize_ref if reference else engram_sinkhorn_finalize
    grad_input = grad.flatten()
    if grad.dtype == torch.float8_e4m3fn:
        grad_input = grad_input.float()
    base = prepare(grad_input, momentum.flatten(), beta).view_as(momentum)
    del grad_input
    lengths = torch.linalg.vector_norm(base, dim=1)
    total = lengths.sum()
    dist.all_reduce(total, group=group)
    rows = global_rows if global_rows is not None else weight.size(0) * dist.get_world_size(group)
    keep = lengths > total / rows * tau
    base.masked_fill_(~keep[:, None], 0)
    row = keep.float()
    col = base.new_ones(weight.size(1))
    sums = torch.empty_like(col)
    if phase_end is not None:
        phase_end()
    for _ in range(k // 2):
        if reference:
            engram_sinkhorn_step_ref(base, row, col, sums, eps)
        else:
            _, partial = engram_sinkhorn_step(base, row, col, eps)
            engram_sinkhorn_step_reduce(partial, sums)
        dist.all_reduce(sums, group=group)
        active = sums > 0 if guard_zero_cols else None
        col.div_(sums.sqrt_().add_(eps))
        if active is not None:
            col.masked_fill_(~active, 0)
    if phase_end is not None:
        phase_end()
    direction = finish(base, row, col, eps, math.sqrt(weight.size(1)))
    result = weight.float().sub_(direction, alpha=weight_step)
    if before_cast is not None:
        before_cast(weight, result, keep)
    weight.copy_(result.clamp_(-448, 448))
    return keep


def seeds(rows, rank):
    generator = torch.Generator().manual_seed(1541 + rank)
    tensors = []
    for dtype in (torch.float8_e4m3fn, torch.float32, torch.float8_e4m3fn):
        value = torch.empty((rows, 256), dtype=dtype)
        for block in value.split(4096):
            block.copy_(torch.randn(block.shape, generator=generator))
        tensors.append(value)
    return tensors


def check(recipe, rank, device):
    w, m, g = seeds(1024, rank)
    m[:4].zero_()
    g[:4].zero_()
    outputs = []
    for ref in (True, False):
        weight, momentum, gradient = (x.to(device) for x in (w, m, g))
        mask = update(weight, momentum, gradient, recipe, ref)
        outputs.append((weight.cpu().float(), momentum.cpu(), mask.cpu()))
    for expected, actual in zip(*outputs):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert outputs[1][2].sum().item() == 1020


def measure(host, recipe, ref, args, device):
    w, m, g = (x.to(device) for x in host)
    samples = []
    peaks = []
    for step in range(args.warmup + args.samples):
        w.copy_(host[0])
        m.copy_(host[1])
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        idle = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        update(w, m, g, recipe, ref)
        torch.npu.synchronize()
        elapsed = time.perf_counter_ns() - start
        if step >= args.warmup:
            samples.append(elapsed)
            peaks.append(torch.npu.max_memory_allocated())
    # Inspect evenly spaced rows after the timed step, including the tail of each shard.
    indices = torch.linspace(0, w.size(0) - 1, 257, dtype=torch.float64).long()
    sampled_weights = w.view(torch.uint8).index_select(0, indices.to(device)).cpu()
    sampled_momentum = m.index_select(0, indices.to(device)).cpu()
    assert torch.isfinite(sampled_momentum).all()
    assert torch.isfinite(sampled_weights.view(torch.float8_e4m3fn).float()).all()
    durations = torch.tensor(samples, device=device)
    dist.all_reduce(durations, op=dist.ReduceOp.MAX)
    ms = [t / 1e6 for t in durations.tolist()]
    mem = torch.tensor([idle, max(peaks)], device=device)
    dist.all_reduce(mem, op=dist.ReduceOp.MAX)
    return dict(samples_ms=ms, p50_ms=statistics.median(ms),
                p95_ms=sorted(ms)[math.ceil(.95 * len(ms)) - 1],
                resident_bytes=mem[0].item(), peak_allocated_bytes=mem[1].item()), (sampled_weights, sampled_momentum)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=3_000_000)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    device = torch.device('npu', rank)
    dist.init_process_group('hccl')
    try:
        recipes = [(0.9, 0.01, 1e-8, 5), (0.95, 0.001, 1e-20, 11)]
        for recipe in recipes:
            check(recipe, rank, device)
        result = dict(rows_per_rank=args.rows, width=256, ranks=dist.get_world_size(),
                      devices=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__,
                      tilelang=tilelang.__version__, device=torch.npu.get_device_name(),
                      warmup=args.warmup, samples=args.samples, checked_rows_per_rank=1024, runs=[])
        host = seeds(args.rows, rank)
        reference_samples = None
        cases = [(recipes[0], True, 'fp8'), (recipes[0], False, 'fp8'),
                 (recipes[1], False, 'fp8'), (recipes[1], False, 'bf16')]
        for recipe, ref, grad_storage in cases:
            if grad_storage == 'bf16':
                # Keep the same numeric gradients to isolate storage and conversion.
                host[2] = host[2].to(torch.bfloat16)
            torch.npu.empty_cache()
            values, sample = measure(host, recipe, ref, args, device)
            if ref:
                reference_samples = sample
            elif recipe == recipes[0]:
                changed = (reference_samples[0] != sample[0]).sum().to(device)
                error = (reference_samples[1] - sample[1]).abs().max().to(device)
                dist.all_reduce(changed)
                dist.all_reduce(error, op=dist.ReduceOp.MAX)
                values['compared_elements'] = sample[0].numel() * dist.get_world_size()
                values['weight_diff_bytes'] = changed.item()
                values['momentum_max_abs'] = error.item()
            result['runs'].append(dict(recipe=recipe, grad_storage=grad_storage, backend='reference' if ref else 'ascend_tilelang', **values))
            if rank == 0:
                print(result['runs'][-1], flush=True)
                args.output.write_text(json.dumps(result, indent=2) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
