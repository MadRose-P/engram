"""Sweep local row counts, separating the device call from one serial host update."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import ActiveRowAdam
from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import SinkhornMomentum
from fsdp_turbo.utils.device import set_accelerator_compatible

import benchmark_sinkhorn_single as device

SIZES = (64, 512, 1024, 2048, 4096, 8192, 16465, 32768, 65536, 80000, 131072, 131073, 262144, 524288)
BACKENDS = ["ds", "tr", "ac"]
LR = 0.0003


def make_optimizers(capacity, rng):
    mesh = SimpleNamespace(device_type="npu", get_group=lambda: dist.group.WORLD)
    reference = torch.randn(capacity, 256, dtype=torch.bfloat16, generator=rng).mul_(0.02)
    copies = {}
    for key in [*BACKENDS, "adam"]:
        w = torch.nn.Parameter(torch.empty_like(reference, pin_memory=True).copy_(reference))
        if key == "adam":
            opt = ActiveRowAdam([w], lr=LR, betas=(0.9, 0.95), eps=1e-8)
        else:
            table = SimpleNamespace(weight=w, embedding_dim=256, mesh=mesh,
                                    logical_num_embeddings=capacity * dist.get_world_size())
            opt = SinkhornMomentum([table], LR)
        opt.initialize_state(w)
        copies[key] = (opt, w)
    return copies


def full_step(opt, grad):
    torch.accelerator.synchronize()
    dist.barrier()
    torch.accelerator.synchronize()
    start = perf_counter_ns()
    opt.step(sparse_gradients=[grad])
    return (perf_counter_ns() - start) / 1e6


@torch.no_grad()
def measure(n, args, copies, rng):
    rank = dist.get_rank()
    seed = args.seed + rank + n
    packed = device.inputs(n, seed)
    errors = device.check(packed, BACKENDS, LR)
    # Preserve failing cases for analysis. A mismatch fails the report, not the
    # collective sequence: leaving one rank early would discard all smaller cases.
    examples = []
    failure = torch.tensor([int(any(any(v) for v in errors.values()))], device=packed[0].device)
    dist.all_reduce(failure)
    if failure.item():
        ref = device.full(packed, "ds", LR)
        actual = device.full(packed, "tr", LR)
        for i, j in (ref[0] != actual[0]).nonzero()[:8].tolist():
            examples.append(dict(row=i, col=j, before=int(packed[0][i, j]),
                                 reference=int(ref[0][i, j]), actual=int(actual[0][i, j])))
        print("device mismatch", rank, n, errors, examples, flush=True)
    marks = [torch.accelerator.Event(enable_timing=True) for _ in range(2)]
    times = {k: [] for k in BACKENDS}
    peak = {}
    for i in range(-3, args.device_repeats):
        for key in device.order(BACKENDS, i):
            if i == -1:
                torch.accelerator.synchronize()
                torch.accelerator.reset_peak_memory_stats()
                before = torch.accelerator.memory_allocated()
            value = device.full(packed, key, LR, marks)
            if i == -1:
                # device.full clones W and M for each invocation, not part of scratch.
                peak[key] = torch.accelerator.max_memory_allocated() - before - n * 256 * 5
            if i >= 0:
                times[key].append(value)
    del packed
    host = {k: [] for k in copies}
    # Each block uses a new, sorted random subset. Scatter and gather are timed;
    # coalescing, gradient generation and synchronization are outside the window.
    for i in range(-2, args.host_repeats):
        ids = torch.randperm(args.capacity, generator=rng)[:n].sort().values
        g = torch.randn(n, 256, generator=rng).mul_(0.01)
        g[::128].zero_()
        grad = torch.sparse_coo_tensor(ids[None], g, (args.capacity, 256), is_coalesced=True)
        for key in device.order(list(copies), i):
            if key != "adam":
                device.select(key)
            elapsed = full_step(copies[key][0], grad)
            if i >= 0:
                host[key].append(elapsed)
    ref, w = copies["ds"]
    final_errors = {}
    for key in ("tr", "ac"):
        bad_w = bad_m = 0
        alt, other = copies[key]
        for rows in ids.split(16384):
            bad_w += int((w[rows].view(torch.int16) != other[rows].view(torch.int16)).sum())
            bad_m += int((ref.state[w]["momentum"][rows].view(torch.int32) !=
                          alt.state[other]["momentum"][rows].view(torch.int32)).sum())
        final_errors[key] = [bad_w, bad_m]
    return dict(rows=n, device_ms=times, extra_bytes=peak, host_ms=host, device_errors=errors,
                checked_final_rows=n, final_errors=final_errors, examples=examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--capacity", type=int, default=3_000_320)
    p.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    p.add_argument("--seed", type=int, default=1541)
    p.add_argument("--device-repeats", type=int, default=24)
    p.add_argument("--host-repeats", type=int, default=12)
    args = p.parse_args(sys.argv[2:])
    assert not args.output.exists() and max(args.sizes) <= args.capacity
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        device.load_extension()
        rng = torch.Generator().manual_seed(args.seed + rank)
        copies = make_optimizers(args.capacity, rng)
        samples = []
        for n in args.sizes:
            samples.append(measure(n, args, copies, rng))
            if not rank:
                print("completed", n, flush=True)
        ranks = [None] * world
        dist.all_gather_object(ranks, dict(samples=samples, cpus=sorted(os.sched_getaffinity(0))))
        if not rank:
            report = dict(world=world, seed=args.seed, cards=visible_devices(), capacity=args.capacity,
                          ranks=ranks, passed=not any(any(v) for r in ranks for c in r["samples"]
                                                      for kind in ("device_errors", "final_errors")
                                                      for v in c[kind].values()), pinned=all(w.is_pinned() for _, w in copies.values()))
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
