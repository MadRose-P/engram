"""Measure one update with 1/2/4 owners on the same four leased NPUs (no model)."""
import argparse
import hashlib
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
import tilelang

from benchmark_sinkhorn_activity import refresh_lookup
from benchmark_sinkhorn_tilelang import update
from sinkhorn_tilelang_update import RECIPE, WIDTH, update_chunked

ROWS = 3_000_320
BLOCK = ROWS // 4
CASES = ("official_hbm", "fused_hbm", "fused_ddr")
PHASES = ("prepare", "balance_x5", "writeback", "core")
HOST_PHASES = ("gradient", "h2d", *PHASES, "d2h", "refresh", "window")


def summary(samples, names):
    output = {}
    for name, values in zip(names, zip(*samples, strict=True), strict=True):
        ordered = sorted(values)
        output[name] = dict(p50=statistics.median(values), p95=ordered[math.ceil(.95 * len(values)) - 1],
                            raw=[round(v, 6) for v in values])
    return output


def run_case(count, rows, group, device, args):
    # Repeat the same block for all owners: the strong-scaling case is byte-identical
    # before sharding. Rows with a historical momentum include rows with zero G.
    generator = torch.Generator().manual_seed(1541)
    order = torch.randperm(BLOCK, generator=generator)
    active = order[:56_256]
    offsets = torch.arange(rows // BLOCK).view(-1, 1) * BLOCK
    hits = (order[:450] + offsets).flatten().sort().values
    kept = (active + offsets).flatten()
    expected = torch.zeros(rows, dtype=torch.bool)
    expected[kept] = True
    old_w = torch.full((rows, WIDTH), 0.015625).to(torch.float8_e4m3fn).view(torch.uint8)
    old_m = torch.zeros((rows, WIDTH), dtype=torch.float32)
    history = torch.randn((len(active), WIDTH), generator=generator)
    # A small set of axis-aligned directions forces observable FP8 changes.
    history[-WIDTH:] = torch.eye(WIDTH)
    old_m[kept] = history.repeat(rows // BLOCK, 1)
    incoming = torch.randn((450, WIDTH), generator=generator).repeat(rows // BLOCK, 1)
    grad = torch.empty((rows, WIDTH), device=device, dtype=torch.bfloat16)
    host_w = torch.empty_like(old_w, pin_memory=True)
    host_m = torch.empty_like(old_m, pin_memory=True)
    lookup = torch.full((rows, WIDTH), 0.015625, dtype=torch.bfloat16)
    reference = None
    results = {name: [] for name in CASES}
    checks = {}

    def fill():
        grad.zero_()
        grad.index_copy_(0, hits.to(device), incoming.bfloat16().to(device))

    def prepare():
        torch.npu.synchronize()
        dist.barrier(group=group)
        torch.npu.synchronize()

    def measure(case, check):
        nonlocal reference
        host = case == "fused_ddr"
        events = [torch.npu.Event(enable_timing=True) for _ in range(6)]
        cursor = iter(events)

        def mark():
            next(cursor).record()

        if host:
            host_w.copy_(old_w)
            host_m.copy_(old_m)
        else:
            fill()
            w, m = old_w.to(device), old_m.to(device)
        prepare()
        start = time.perf_counter_ns()
        if host:
            fill()
            torch.npu.synchronize()
        filled = time.perf_counter_ns()
        mark()
        if host:
            w = host_w.to(device, non_blocking=True)
            m = host_m.to(device, non_blocking=True)
        mark()
        tensors = w.view(torch.float8_e4m3fn), m, grad
        if case == "official_hbm":
            mask = update(*tensors, RECIPE, group=group, global_rows=rows * count, phase_end=mark)
        else:
            mask = update_chunked(*tensors, 131_072, "fused_prepare_writeback", group=group,
                                  global_rows=rows * count, phase_end=mark)
        mark()
        if host:
            host_w.copy_(w, non_blocking=True)
            host_m.copy_(m, non_blocking=True)
        mark()
        if host:
            keep = mask.cpu()
            copied = time.perf_counter_ns()
            refresh_lookup(host_w, keep, lookup)
        torch.npu.synchronize()
        stop = time.perf_counter_ns()
        if check:
            keep = mask.cpu()
            weight, momentum = (host_w, host_m) if host else (w.cpu(), m.cpu())
            hashes = [hashlib.sha256(memoryview(t.numpy())).hexdigest() for t in (weight, momentum, keep)]
            if reference is None:
                reference = hashes
            changed = int((weight[kept] != old_w[kept]).sum())
            if hashes != reference or not torch.equal(keep, expected) or not changed:
                raise RuntimeError(f"Different output for {count}/{rows}/{case}")
            if host and not torch.equal(lookup[kept], weight[kept].view(torch.float8_e4m3fn).float().bfloat16()):
                raise RuntimeError("Stale BF16 lookup")
            checks[case] = dict(sha256=hashes, changed=changed)
        h2d, prep, balance, write, d2h = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        core = [prep, balance, write, events[1].elapsed_time(events[4])]
        if host:
            return [(filled - start) / 1e6, h2d, *core, d2h, (stop - copied) / 1e6, (stop - start) / 1e6]
        return core

    for i in range(args.warmup + args.repeats):
        for name in CASES if i % 2 == 0 else reversed(CASES):
            timing = measure(name, i == 0)
            if i >= args.warmup:
                results[name].append(timing)
    # Separately measure six back-to-back reductions, not six barriers. This
    # is a latency probe, not an additive estimate of stall time in the update.
    small = torch.zeros(1, device=device)
    vector = torch.zeros(WIDTH, device=device)
    collectives = []
    for i in range(args.warmup + args.repeats):
        events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
        prepare()
        events[0].record()
        dist.all_reduce(small, group=group)
        events[1].record()
        for _ in range(5):
            dist.all_reduce(vector, group=group)
        events[2].record()
        torch.npu.synchronize()
        if i >= args.warmup:
            collectives.append([events[0].elapsed_time(events[1]), events[1].elapsed_time(events[2]),
                                events[0].elapsed_time(events[2])])
    results["allreduce_probe"] = collectives
    timings = {}
    for name, samples in results.items():
        values = torch.tensor(samples, dtype=torch.float32, device=device)
        dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
        keys = {"fused_ddr": HOST_PHASES, "allreduce_probe": ("scalar", "five_vectors", "six_total")}
        timings[name] = summary(values.cpu().tolist(), keys.get(name, PHASES))
    rank_data = [None] * count
    dist.all_gather_object(rank_data, dict(checks=checks, affinity=sorted(os.sched_getaffinity(0)),
                                          samples_ms=results), group=group)
    return dict(owners=count, local_rows=rows, global_rows=count*rows, hit_rows=len(hits),
                kept_rows=len(kept), ranks=rank_data, ms=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--skip-single", action="store_true", help="Skip single-rank HCCL groups if unsupported")
    parser.add_argument("--reverse", action="store_true", help="Run the shape sweep in reverse order")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("At least one warmup and one sample required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Use a new results file for each run")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    # A Gloo subgroup inherits a bound NPU device from an HCCL world in torch 2.10.
    # Keep WORLD on CPU and explicitly bind only the measured HCCL subgroups.
    dist.init_process_group("gloo")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Launch with four local ranks")
        rank = dist.get_rank()
        sizes = (2, 4) if args.skip_single else (1, 2, 4)
        # Idle ranks wait on the host, not in an overlapping WORLD HCCL collective.
        control = dist.group.WORLD
        groups = {p: dist.new_group(list(range(p)), backend="hccl", device_id=device) for p in sizes}
        report = dict(cards=visible_devices(), device=torch.npu.get_device_name(), recipe=RECIPE,
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, tilelang=tilelang.__version__,
                      width=WIDTH, warmup=args.warmup, repeats=args.repeats, reverse=args.reverse,
                      sample_columns=dict(official_hbm=PHASES, fused_hbm=PHASES, fused_ddr=HOST_PHASES,
                                          allreduce_probe=("scalar", "five_vectors", "six_total")),
                      cases=[], complete=False)
        cases = [(p, ROWS // p) for p in sizes] + [(4, ROWS), (2, ROWS)]
        if args.reverse:
            cases.reverse()
        for p, rows in cases:
            dist.barrier(group=control)
            if rank < p:
                torch.npu.empty_cache()
                result = run_case(p, rows, groups[p], device, args)
                if rank == 0:
                    report["cases"].append(result)
                    report["complete"] = len(report["cases"]) == len(cases)
                    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                    print(p, rows, {k: round(v["p50"], 3) for k, v in result["ms"]["fused_ddr"].items()},
                          flush=True)
            dist.barrier(group=control)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
