"""Replay one VP4 update through the FSDPTurbo interface; no host table or training loop."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum_triton as tr
from fsdp_turbo.ops.sinkhorn_momentum._balance import _balance
from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_ascendc.build import load_extension
from sinkhorn_ascendc import invoke
import fsdp_deepseek  # noqa: F401
from tile_kernels.config import get_num_vec_cores

SIZES = [1794, 9870, 16465, 32931, 71299, 86933, 200000, 500000]
NAMES = {"ds": "tilelang", "tr": "triton", "ac": "ascendc", "direct": "tilekernels"}
GLOBAL = 384_006_168


@registry.register_op("sinkhorn_momentum", "tilekernels", devices=("npu",))
def direct(weight, momentum, grad, step, global_rows, group):
    # Benchmark-only dispatch slot. Use the same Ascend C kernels without torch.ops.
    n, cores = len(grad), get_num_vec_cores()
    lengths = momentum.new_empty(n)
    if n:
        invoke(0, cores, n, grad, momentum, None, None, lengths, None, None)

    def update_rows(rows, cols):
        sums = cols.clone()
        norms = torch.empty_like(rows)
        partial = cols.new_empty((cores, 256))
        invoke(1, cores, n, grad, momentum, rows, sums, norms, partial, None)
        invoke(3, cores, n, grad, momentum, None, sums, None, partial, None)
        return sums

    rows, cols, keep = _balance(lengths, global_rows, group, update_rows)
    if n:
        invoke(2, cores, n, grad, momentum, rows, cols, None, None, weight, step=-step)
    return keep


def inputs(n, seed):
    rng = torch.Generator().manual_seed(seed)
    grad = torch.randn((n, 256), generator=rng).bfloat16()
    momentum = torch.randn((n, 256), generator=rng).mul_(0.02)
    weight = torch.randn((n, 256), generator=rng).mul_(0.02).to(torch.float8_e4m3fn)
    grad[::128] = 0
    momentum[::256] = 0
    grad[:, 0] = momentum[:, 0] = 0
    device = torch.accelerator.current_accelerator()
    return weight.view(torch.uint8).to(device), momentum.to(device), grad.to(device)


def select(name):
    registry.set_ops_backend_config({"sinkhorn_momentum": NAMES[name]})
    # Resolve dispatch outside the timing window just as in a warmed training loop.
    registry._CALLABLE_CACHE["sinkhorn_momentum"] = {
        "npu": registry._BACKEND_REGISTRY["sinkhorn_momentum"][NAMES[name]]["npu"]}


def order(names, i):
    cycle = names if i // len(names) % 2 == 0 else names[::-1]
    shift = i % len(names)
    return cycle[shift:] + cycle[:shift]


def full(initial, name, step, marks=None):
    select(name)
    w, m, g = initial
    w = w.clone().view(torch.float8_e4m3fn)
    m = m.clone()
    if marks:
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter_ns()
        marks[0].record()
    keep = sinkhorn_momentum(w, m, g, step, GLOBAL, dist.group.WORLD)
    if marks:
        marks[1].record()
        marks[1].synchronize()
        elapsed = (perf_counter_ns() - start) / 1.e6
        return [elapsed, marks[0].elapsed_time(marks[1])]
    return w.view(torch.uint8), m, keep


def check(initial, names, step):
    ref = full(initial, "ds", step)
    diffs = {}
    for name in names:
        if name == "ds":
            continue
        actual = full(initial, name, step)
        diffs[name] = [int((x.view(torch.uint8) != y.view(torch.uint8)).sum()) for x, y in zip(ref, actual)]
    return diffs


def bench(args, n):
    initial = inputs(n, args.seed + dist.get_rank())
    diffs = check(initial, args.names, 0.0003)
    marks = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    times = {name: [] for name in args.names}
    for i in range(-args.warmup, args.repeat):
        for name in order(args.names, i):
            sample = full(initial, name, 0.0003, marks)
            if i >= 0:
                times[name].append(sample)
    return dict(n=n, diffs=diffs, ms=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--names", nargs="+", choices=list(NAMES), default=list(NAMES))
    parser.add_argument("--seed", type=int, default=2847)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=40)
    parser.add_argument("--edges", action="store_true")
    args = parser.parse_args(sys.argv[2:])
    assert not args.output.exists()
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 4
        load_extension()
        cases, edges = [], []
        for n in args.sizes:
            case = bench(args, n)
            cases.append(case)
            if not rank:
                print("rows", n, "diffs", case["diffs"], flush=True)
        if args.edges:
            for i, n in enumerate([0, 1, 15, 16, 17, 255, 256, 257, 16383, 16384, 16385, 71299]):
                count = n if n or not rank else 17
                initial = inputs(count, args.seed + 100 + rank + i * 4)
                for step in (0.00003, 0.00018, 0.0003):
                    edges.append([count, step, check(initial, args.names, step)])
        ranks = [None] * 4
        dist.all_gather_object(ranks, dict(cases=cases, edges=edges, cpus=sorted(os.sched_getaffinity(0))))
        if not rank:
            report = dict(cards=visible_devices(), names=args.names, warmup=args.warmup, repeat=args.repeat,
                          seed=args.seed, queue=os.getenv("TASK_QUEUE_ENABLE"), algo=os.getenv("HCCL_ALGO"),
                          source=hashlib.sha256(Path(tr.__file__).read_bytes()).hexdigest(), ranks=ranks)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
