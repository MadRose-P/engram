"""Paired A/B replay of the same shards. C is measured in the PTB driver with its pipeline."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

import torch
import torch.distributed as dist
import torch_npu
from sinkhorn_update import BACKENDS, FUSED_TRANSFER_ROWS, RECIPE, WIDTH, update

BLOCK = 750080
ROWS = BLOCK * 4
PHASES = ("prepare", "balance", "writeback", "device", "wall")
PROFILES = {"sparse": (450, 450), "history": (450, 56256), "long_history": (450, 675072),
            "busy": (675072, 675072), "dense": (BLOCK, BLOCK)}


def inputs(name, rows, device):
    # Every group of BLOCK rows is identical, including under a different sharding.
    hits, kept = PROFILES[name]
    repeats = rows // BLOCK
    rng = torch.Generator().manual_seed(1541)
    order = torch.randperm(BLOCK, generator=rng)
    g = torch.zeros(BLOCK, WIDTH, dtype=torch.bfloat16)
    m = torch.zeros(BLOCK, WIDTH)
    g[order[:hits]] = torch.randn(hits, WIDTH, generator=rng).bfloat16()
    m[order[:kept]] = torch.randn(kept, WIDTH, generator=rng)
    # Guarantee at least one movement per column, even with the default small step.
    m[order[:WIDTH]] = torch.eye(WIDTH)
    g[order[:WIDTH]] = torch.eye(WIDTH).bfloat16()
    w = torch.full((BLOCK, WIDTH), 0.015625).to(torch.float8_e4m3fn).view(torch.uint8)
    return tuple(x.repeat(repeats, 1).to(device) for x in (w, m, g))


def barriers():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def check(initial):
    old_w, old_m, g = initial
    checks = {}
    ref = None
    for name in BACKENDS:
        w, m = old_w.clone(), old_m.clone()
        mask = update(w.view(torch.float8_e4m3fn), m, g, backend=name)
        if ref is None:
            ref = w, m, mask
        # Compare every byte of W, every M value and every keep bit.
        stats = torch.stack([(w != ref[0]).sum(), (m != ref[1]).sum(), (mask != ref[2]).sum(),
                             mask.sum(), (w.view(torch.float8_e4m3fn).float() != 0.015625).sum(),
                             (~m.isfinite()).sum(), (~w.view(torch.float8_e4m3fn).float().isfinite()).sum()])
        dist.all_reduce(stats)
        wd, md, kd, kept, moves, invalid_m, invalid_w = stats.tolist()
        if wd or md or kd or invalid_m or invalid_w or not moves:
            raise RuntimeError((name, stats.tolist()))
        checks[name] = dict(weight_diff_bytes=wd, momentum_diff=md, mask_diff=kd, kept=kept, moved=moves)
        del w, m, mask
    return checks


def replay(initial, name):
    old_w, old_m, g = initial
    w, m = old_w.clone().view(torch.float8_e4m3fn), old_m.clone()
    events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
    it = iter(events)

    def mark():
        next(it).record()

    barriers()
    started = time.perf_counter_ns()
    mark()
    mask = update(w, m, g, backend=name, phase_end=mark)
    mark()
    torch.npu.synchronize()
    wall = (time.perf_counter_ns() - started) / 1.e6
    return [a.elapsed_time(b) for a, b in zip(events, events[1:])] + [events[0].elapsed_time(events[-1]), wall]


def trace(initial, name, directory):
    from profile_sinkhorn_focus import profiler
    w, m, g = initial
    w, m = w.clone().view(torch.float8_e4m3fn), m.clone()
    barriers()
    with profiler(directory / name) as prof:
        barriers()
        with torch.profiler.record_function("Engram/" + name):
            update(w, m, g, backend=name)
        torch.npu.synchronize()
        if prof is not None:
            prof.step()
    barriers()


def peak(name, rows, device):
    # No replay caches, references or profiling allocations here.
    gc.collect()
    torch.npu.empty_cache()
    w, m, g = inputs("dense", rows, device)
    barriers()
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    mask = update(w.view(torch.float8_e4m3fn), m, g, backend=name)
    torch.npu.synchronize()
    return [before, torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved()]


def run(name, rows, args, device):
    world = dist.get_world_size()
    initial = inputs(name, rows, device)
    checks = check(initial)
    hits, kept = PROFILES[name]
    if checks["official"]["kept"] != kept * (rows // BLOCK) * world:
        raise RuntimeError("Unexpected activity")
    samples = {b: [] for b in BACKENDS}
    for i in range(-args.warmup, args.repeats):
        # Cycle the first implementation so each occupies every position equally.
        for backend in BACKENDS[i % 3:] + BACKENDS[:i % 3]:
            values = replay(initial, backend)
            if i >= 0:
                samples[backend].append(values)
    per_rank = [None] * world
    dist.all_gather_object(per_rank, samples)
    if name == "dense" and args.profile:
        for backend in BACKENDS:
            trace(initial, backend, args.profile)
    del initial
    metrics = {}
    for backend in BACKENDS:
        steps = [[max(values) for values in zip(*parts, strict=True)]
                 for parts in zip(*(d[backend] for d in per_rank), strict=True)]
        metrics[backend] = {key: [statistics.median(vals), sorted(vals)[math.ceil(len(vals) * .95) - 1]]
                            for key, vals in zip(PHASES, zip(*steps, strict=True), strict=True)}
    if name == "dense":
        for backend in BACKENDS:
            mem = torch.tensor(peak(backend, rows, device), dtype=torch.long, device=device)
            dist.all_reduce(mem, op=dist.ReduceOp.MAX)
            metrics[backend]["bytes_before_peak_reserved"] = mem.tolist()
            del mem
    return dict(profile=name, rows_per_rank=rows, hit_rows_per_rank=hits * (rows // BLOCK),
                kept_rows_per_rank=kept * (rows // BLOCK), checks=checks, summary=metrics, ranks=per_rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="Separate untimed dense traces (rank 0)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats <= 0 or args.repeats % 3 or args.output.exists():
        parser.error("Use a fresh output, positive warmup and repeats divisible by 3")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        barriers()
        p = dist.get_world_size()
        if p not in (1, 2, 4):
            raise ValueError("Use 1, 2 or 4 owners")
        report = dict(cards=visible_devices(), world=p, device=torch.npu.get_device_name(), recipe=RECIPE,
                      fused_transfer_rows=FUSED_TRANSFER_ROWS, buffers=4, rows_per_vf=16, norms_per_vector=16,
                      width=WIDTH, warmup=args.warmup, repeats=args.repeats, phases=PHASES,
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, cases=[], passed=False)
        work = [(name, ROWS) for name in PROFILES]
        if p > 1:
            work.insert(0, ("history", ROWS // p))
        args.output.parent.mkdir(exist_ok=True, parents=True)
        for name, rows in work:
            case = run(name, rows, args, device)
            report["cases"].append(case)
            if not dist.get_rank():
                print(name, rows, case["summary"], flush=True)
                report["passed"] = len(report["cases"]) == len(work)
                args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
