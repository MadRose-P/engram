"""Sweep nonzero gradient and historical momentum coverage on leased Ascend ranks.

Use torchrun. Each sample starts with the same table and optimizer state. We
time the HBM update alone, then a separate host update from a coalesced CPU
gradient through BF16 lookup refresh. These are not timings of a model step.
"""
import argparse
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

from benchmark_sinkhorn_tilelang import update
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH, update_chunked


MODES = ("baseline", "fused_prepare_writeback")


def kernel(mode, w, m, g, *, empty=False):
    if mode == "baseline":
        return update(w, m, g, RECIPE, guard_zero_cols=empty)
    return update_chunked(w, m, g, 131_072, mode)


def sync_start():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()
    return time.perf_counter_ns()


def summarize(samples, device):
    # Each stage and the full interval have their own slowest rank.
    values = torch.tensor(samples, dtype=torch.int64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    result = {}
    for key, times in zip(("hbm", "gradient", "stage_update_commit", "refresh", "host_total"),
                          values.T.tolist(), strict=True):
        ms = [t / 1e6 for t in times]
        result[key] = dict(p50=statistics.median(ms), p95=sorted(ms)[math.ceil(.95*len(ms))-1], raw=ms)
    return result


def check(w0, m0, g, expected, empty):
    ref = None
    for mode in MODES:
        w, m = w0.clone(), m0.clone()
        keep = kernel(mode, w, m, g, empty=empty)
        if ref is None:
            ref = w, m, keep
        else:
            stats = torch.stack([
                (w.view(torch.uint8) != ref[0].view(torch.uint8)).sum(),
                (m != ref[1]).sum(), (keep != ref[2]).sum(), (keep != expected).sum(),
                (~w.float().isfinite()).sum(), keep.sum(),
                (w.float() != w0.float()).any(dim=1).sum(),
            ])
            dist.all_reduce(stats)
            counts = dict(zip(("weight_byte_diff", "momentum_diff", "mask_diff", "unexpected_mask",
                               "nonfinite", "kept", "changed"), stats.tolist(), strict=True))
            if any(stats.tolist()[:5]):
                raise RuntimeError(counts)
            return counts


def measure_memory(args, mode, placement, w0, m0, g, fill, lookup, expected):
    """Isolate one table. Only the measured path's tensors may be live on the NPU."""
    device = g.device
    on_host = placement == "ddr"
    if on_host:
        host_w = torch.empty_like(w0, pin_memory=True)
        host_m = torch.empty_like(m0, pin_memory=True)
    empty = not expected.any()
    snapshots = []
    for i in range(args.warmup + args.repeats):
        if on_host:
            host_w.copy_(w0)
            host_m.copy_(m0)
        else:
            fill()
            w, m = w0.to(device), m0.to(device)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        dist.barrier()
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        if on_host:
            fill()
            torch.npu.synchronize()
        after_fill = torch.npu.max_memory_allocated()
        if on_host:
            w, m = host_w.to(device, non_blocking=True), host_m.to(device, non_blocking=True)
        keep = kernel(mode, w.view(torch.float8_e4m3fn), m, g, empty=empty)
        if on_host:
            host_w.copy_(w, non_blocking=True)
            host_m.copy_(m, non_blocking=True)
            mask = keep.cpu()
            refresh_lookup(host_w, mask, lookup)
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        reserved = torch.npu.max_memory_reserved()
        if not torch.equal(keep.cpu(), expected):
            raise RuntimeError("Unexpected mask in isolated measurement")
        del keep, w, m
        torch.npu.synchronize()
        if i >= args.warmup:
            snapshots.append([before, after_fill, peak, reserved])
    stats = torch.tensor(snapshots, device=device, dtype=torch.int64)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    return dict(zip(("before_bytes", "through_fill_peak_bytes", "peak_bytes", "reserved_peak_bytes"),
                    stats.T.tolist(), strict=True))


def refresh_lookup(host_w, mask, lookup):
    selected = mask.nonzero().flatten()
    rows = host_w.index_select(0, selected).view(torch.float8_e4m3fn).float().to(torch.bfloat16)
    lookup.index_copy_(0, selected, rows)
    return selected.numel()


def run_case(args, device, initial, order, hit, history, case_id):
    w0, m_seed, values = initial
    n, h = round(args.rows * hit), round(args.rows * history)
    # Sorted, coalesced sparse indices as in State.collect_gradient. History
    # covers a disjoint set so the expected mask includes rows with G=0.
    indices = order[:n].sort().values
    historical = order[n:n+h]
    expected = torch.zeros(args.rows, dtype=torch.bool)
    expected[order[:n+h]] = True
    g = torch.zeros((args.rows, WIDTH), dtype=torch.bfloat16, device=device)
    initial_m = torch.zeros_like(m_seed)
    if h:
        initial_m.index_copy_(0, historical, m_seed.index_select(0, historical))
    grad = values[:n]

    def fill():
        g.zero_()
        if n:
            scaled = grad.div(dist.get_world_size()).to(torch.bfloat16)
            g.index_copy_(0, indices.to(device), scaled.to(device))

    lookup = w0.view(torch.float8_e4m3fn).float().to(torch.bfloat16)
    if args.memory_only:
        memory = {}
        for placement in ("hbm", "ddr"):
            memory[placement] = {}
            for mode in MODES:
                memory[placement][mode] = measure_memory(
                    args, mode, placement, w0, initial_m, g, fill, lookup, expected)
        return dict(gradient_rows_per_rank=n, history_only_rows_per_rank=h, memory=memory)

    m0 = initial_m.to(device)
    weight = w0.view(torch.float8_e4m3fn).to(device)
    fill()
    empty = n + h == 0
    counts = check(weight, m0, g, expected.to(device), empty)
    host_w = torch.empty_like(w0, pin_memory=True)
    host_m = torch.empty_like(m_seed, pin_memory=True)
    timings = {key: [] for key in MODES}
    for i in range(args.warmup + args.repeats):
        for mode in MODES[::1 if (case_id + i) % 2 == 0 else -1]:
            w, m = weight.clone(), m0.clone()
            t = sync_start()
            kernel(mode, w, m, g, empty=empty)
            torch.npu.synchronize()
            hbm = time.perf_counter_ns() - t
            del w, m
            # Restore the authoritative host state outside the measurement.
            host_w.copy_(w0)
            host_m.copy_(initial_m)
            t0 = sync_start()
            fill()
            torch.npu.synchronize()
            t1 = time.perf_counter_ns()
            w = host_w.to(device, non_blocking=True)
            m = host_m.to(device, non_blocking=True)
            keep = kernel(mode, w.view(torch.float8_e4m3fn), m, g, empty=empty)
            host_w.copy_(w, non_blocking=True)
            host_m.copy_(m, non_blocking=True)
            mask = keep.cpu()
            t2 = time.perf_counter_ns()
            refresh_lookup(host_w, mask, lookup)
            t3 = time.perf_counter_ns()
            del w, m, mask, keep
            if i >= args.warmup:
                timings[mode].append((hbm, t1-t0, t2-t1, t3-t2, t3-t0))
    return dict(gradient_rows_per_rank=n, history_only_rows_per_rank=h, **counts,
                ms={key: summarize(samples, device) for key, samples in timings.items()})


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=3_000_320)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=1541)
    p.add_argument("--memory-only", action="store_true", help="Measure each placement without on-device references")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.rows < 2048 or args.repeats < 1 or args.warmup < 1:
        p.error("require rows >= 2048 and positive repeats and warmup")
    torch.set_num_threads(4)
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        rng = torch.Generator().manual_seed(args.seed + dist.get_rank())
        order = torch.randperm(args.rows, generator=rng)
        shape = (args.rows, WIDTH)
        w = torch.randn(shape, generator=rng).mul_(.02).to(torch.float8_e4m3fn).view(torch.uint8)
        initial = w, torch.randn(shape, generator=rng), torch.randn(shape, generator=rng)
        result = dict(device=torch.npu.get_device_name(), ranks=dist.get_world_size(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, tilelang=tilelang.__version__,
                      rows_per_rank=args.rows, width=WIDTH, recipe=RECIPE, weight_step=WEIGHT_STEP,
                      seed=args.seed, repeats=args.repeats, warmup=args.warmup, devices=visible_devices(), cases=[])
        for i, (hit, history) in enumerate(((.0006, 0), (.8, 0), (.0006, .0744), (.9, 0),
                                            (.01, 0), (.5, 0), (.075, 0), (1., 0), (.0006, .8994), (0., 0))):
            case = run_case(args, device, initial, order, hit, history, i)
            result["cases"].append(case)
            if dist.get_rank() == 0:
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                if args.memory_only:
                    print(hit, history, [max(v["peak_bytes"]) for x in case["memory"].values()
                                         for v in x.values()], flush=True)
                else:
                    print(hit, history, case["kept"], [v["host_total"]["p50"] for v in case["ms"].values()], flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
