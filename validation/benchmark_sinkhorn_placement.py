"""Time a row-sharded Engram update with equal inputs and CPU budgets on leased NPUs.

By default ranks use the four-CPU NUMA placement helper. For other CPU budgets
launch each rank under numactl and pass --bound and --cpu-threads together.
PYTHONPATH must include the pinned FSDPTurbo checkout and its tools directory.
"""

import argparse
import gc
import json
import math
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from benchmark_sinkhorn_local import bind_rank

if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

import torch
import torch.distributed as dist

import benchmark_sinkhorn_momentum as upstream
from deepseek_sinkhorn_reference import load_official_functions
from fsdp_turbo.ops.engram_sinkhorn import SinkhornDDRWorkspace, SinkhornRecipe, sinkhorn_step_
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible


WIDTH = 256
MODES = ("reference_hbm", "project_hbm", "project_ddr", "reference_ddr")


def reference_update(weight, momentum, grad, recipe, group):
    prepare, row_step, finish = load_official_functions()
    base = prepare(grad.flatten().float(), momentum.flatten(), recipe.beta).view_as(momentum)
    lengths = torch.linalg.vector_norm(base, dim=1)
    total = lengths.sum()
    dist.all_reduce(total, group=group)
    # The benchmark uses equal, all-valid shards. Their total row count is known.
    threshold = total / (weight.size(0) * dist.get_world_size(group)) * recipe.tau
    keep = lengths > threshold
    base.masked_fill_(~keep[:, None], 0)
    row_scale = keep.float()
    col_scale = base.new_ones(WIDTH)
    col_sumsq = torch.empty_like(col_scale)
    for _ in range(recipe.iterations // 2):
        row_step(base, row_scale, col_scale, col_sumsq, recipe.eps)
        dist.all_reduce(col_sumsq, group=group)
        col_scale.div_(col_sumsq.sqrt_().add_(recipe.eps))
    direction = finish(base, row_scale, col_scale, recipe.eps, math.sqrt(WIDTH))
    result = weight.float().sub_(direction, alpha=recipe.gamma * recipe.lr)
    weight.copy_(result.clamp_(-448, 448))
    return keep


def reference_ddr(weight, momentum, grad, device, recipe, group):
    # Bulk staging is deliberately simple. All three inputs originate in pinned DDR.
    w, m, g = (t.to(device, non_blocking=True) for t in (weight, momentum, grad))
    keep = reference_update(w, m, g, recipe, group)
    weight.copy_(w, non_blocking=True)
    momentum.copy_(m, non_blocking=True)
    return keep.cpu()


def compare_outputs(reference, weight, momentum, keep, device):
    rw, rm, rk = reference
    counters = torch.zeros(4, dtype=torch.float64)
    for offset in range(0, weight.shape[0], 8192):
        s = slice(offset, offset + 8192)
        w = weight[s].cpu()
        m = momentum[s].cpu()
        counters[0] += (w.view(torch.uint8) != rw[s].view(torch.uint8)).sum()
        counters[1] = max(counters[1].item(), (w.float() - rw[s].float()).abs().max().item())
        counters[2] = max(counters[2].item(), (m - rm[s]).abs().max().item())
    counters[3] = (keep.cpu() != rk).sum()
    # HCCL may not implement FP64 on all backends. Counts here remain int64.
    counts = counters[[0, 3]].long().to(device)
    maxima = counters[[1, 2]].float().to(device)
    dist.all_reduce(counts)
    dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
    wd, kd = counts.cpu().tolist()
    we, me = maxima.cpu().tolist()
    return dict(weight_diff_bytes=wd, weight_max_abs=we, momentum_max_abs=me, mask_diff_rows=kd)


def benchmark_mode(args, mode, seeds, recipe, device, reference, check):
    group = dist.group.WORLD
    on_host = mode.endswith("_ddr")
    weight, momentum, grad = (t.pin_memory() if on_host else t.to(device) for t in seeds)
    with ExitStack() as stack:
        if mode == "reference_hbm":
            def step():
                return reference_update(weight, momentum, grad, recipe, group)
        elif mode == "reference_ddr":
            def step():
                return reference_ddr(weight, momentum, grad, device, recipe, group)
        elif mode == "project_hbm":
            def step():
                return sinkhorn_step_(weight, momentum, grad, recipe, chunk_rows=args.chunk_rows, shard_group=group)
        else:
            ws = stack.enter_context(SinkhornDDRWorkspace(args.rows, device, chunk_rows=args.chunk_rows,
                                                         cpu_threads=args.cpu_threads))
            def step():
                return ws.step_(weight, momentum, grad, recipe, shard_group=group)

        def reset():
            weight.copy_(seeds[0])
            momentum.copy_(seeds[1])

        if mode.startswith("project"):
            set_ops_backend_config(dict.fromkeys(upstream._OPS, "triton"))
        timing = upstream._measure(step, reset, args, device, group)
        if mode.startswith("project"):
            ops = upstream._OPS if mode == "project_hbm" else (upstream._OPS[1],)
            upstream._validate_backend("triton", device, group, mode, ops)
        stats = asdict(timing)
        stats["idle_bytes_by_rank"] = [p - d for p, d in zip(timing.peak_allocated_bytes_by_rank,
                                                             timing.incremental_peak_bytes_by_rank)]
        if check:
            reset()
            keep = step()
            torch.accelerator.synchronize()
            if reference is None:
                assert mode == "reference_hbm"
                reference = (weight.cpu(), momentum.cpu(), keep.cpu())
            else:
                stats["vs_reference_hbm"] = compare_outputs(reference, weight, momentum, keep, device)
        return stats, reference


@torch.no_grad()
def run(args):
    rank = int(os.environ["LOCAL_RANK"])
    if len(os.sched_getaffinity(0)) != args.cpu_threads:
        raise ValueError("Rank CPU affinity does not match --cpu-threads")
    torch.set_num_threads(args.cpu_threads)
    assert set_accelerator_compatible() == "hccl"
    torch.accelerator.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl")
    try:
        recipe = SinkhornRecipe()
        generator = torch.Generator().manual_seed(1541 + rank)
        seeds = tuple(upstream._random_input(args.rows, WIDTH, dtype, generator)
                      for dtype in (torch.float8_e4m3fn, torch.float32, torch.float8_e4m3fn))
        load_official_functions()
        reference = None
        runs = []
        topology = torch.tensor(sorted(os.sched_getaffinity(0)), device=device)
        cores = [torch.empty_like(topology) for _ in range(dist.get_world_size())]
        dist.all_gather(cores, topology)
        metadata = dict(config=vars(args), recipe=asdict(recipe), torch=str(torch.__version__),
                        npu=torch.accelerator.get_device_name(device), world_size=dist.get_world_size(),
                        leased_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                        cpus=[t.cpu().tolist() for t in cores])
        assert len(set().union(*map(set, metadata["cpus"]))) == args.cpu_threads * dist.get_world_size()
        del cores, topology
        for block in range(args.blocks):
            for mode in (args.modes if block % 2 == 0 else reversed(args.modes)):
                gc.collect()
                torch.accelerator.empty_cache()
                if rank == 0:
                    print(f"Measuring {mode}, block {block + 1}", flush=True)
                stats, reference = benchmark_mode(args, mode, seeds, recipe, device, reference, check=block == 0)
                if rank == 0:
                    runs.append(dict(mode=mode, block=block + 1, **stats))
                    Path(args.output).write_text(json.dumps(dict(**metadata, runs=runs), indent=2))
                    print(mode, stats["p50_ms"],
                          max(stats["peak_allocated_bytes_by_rank"]), stats.get("vs_reference_hbm"), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--chunk-rows", type=int, default=131_072)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    args = parser.parse_args()
    if args.modes[0] != "reference_hbm":
        parser.error("The first mode must be reference_hbm to establish the output reference")
    run(args)
