"""Replay identical host rows through the two registered training paths and time their components."""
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
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum
from fsdp_turbo.ops.sinkhorn_momentum._ascendc.build import load_extension
from fsdp_turbo.utils.device import set_accelerator_compatible
from sinkhorn_update import update
import sinkhorn_tilelang_recompute as adapters
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram import (
    engram_sinkhorn_finalize, engram_sinkhorn_momentum_update, engram_sinkhorn_step, engram_sinkhorn_step_reduce,
)

WIDTH = 256
GLOBAL_ROWS = 12_000_000
STEP = 0.0003


def device_trace(backend, weight, momentum, grad, global_rows=GLOBAL_ROWS):
    """Separate local compute from VP waiting on the current stream, outside the training runs."""
    marks = []

    def mark(name):
        event = torch.npu.Event(enable_timing=True)
        event.record()
        marks.append((name, event))

    kernels = torch.ops.fsdp_turbo
    cores = get_num_vec_cores()
    official = backend == "official"
    mark("start")
    lengths = momentum.new_empty(len(grad))
    if official:
        base = engram_sinkhorn_momentum_update(grad.flatten(), momentum.flatten(), 0.95).view_as(momentum)
        adapters.get_direction_norm_kernel(WIDTH, cores)(base, lengths)
    else:
        kernels._sinkhorn_prepare(grad, momentum, lengths, cores)
    total = lengths.sum()
    mark("prepare")
    dist.all_reduce(total)
    mark("row_reduce")
    keep = lengths > total / global_rows * 0.001
    r = keep.float()
    c = r.new_ones(WIDTH)
    mark("screen")
    for _ in range(5):
        if official:
            norms, partial = engram_sinkhorn_step(base, r, c, 1e-20)
            sums = torch.empty_like(c)
            engram_sinkhorn_step_reduce(partial, sums)
            del norms, partial
        else:
            sums = c.clone()
            kernels._sinkhorn_balance(grad, momentum, r, sums, cores)
        mark("balance")
        dist.all_reduce(sums)
        mark("column_reduce")
        c.div_(sums.sqrt().add_(1e-20)).masked_fill_(sums <= 0, 0)
        mark("scale")
    if official:
        direction = engram_sinkhorn_finalize(base, r, c, 1e-20, 16.0)
        adapters.get_direction_update_kernel(WIDTH, cores)(direction, weight, -STEP)
    else:
        kernels._sinkhorn_writeback(grad, momentum, r, c, weight, -STEP, cores)
    mark("writeback")
    marks[-1][1].synchronize()
    stages = {}
    for (_, start), (name, end) in zip(marks, marks[1:]):
        stages[name] = stages.get(name, 0.0) + start.elapsed_time(end)
    return keep, stages

def digest(*tensors):
    result = hashlib.sha256()
    for tensor in tensors:
        result.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def replay(backend, host_w, host_m, old, ids, values, touched, traced):
    times = {}
    start = prev = perf_counter_ns()

    def mark(name):
        nonlocal prev
        now = perf_counter_ns()
        times[name] = (now - prev) / 1e6
        prev = now

    new = ids[~touched[ids]]
    touched[new] = True
    rows = torch.cat((old, new)).sort().values
    packed = torch.zeros((len(rows), WIDTH), dtype=torch.bfloat16)
    packed.index_copy_(0, torch.searchsorted(rows, ids), values.bfloat16())
    mark("pack")
    device = torch.accelerator.current_accelerator()
    host = host_w.index_select(0, rows).to(torch.float8_e4m3fn)
    mark("gather_w_cast")
    weight = host.to(device)
    mark("h2d_w")
    host = host_m.index_select(0, rows)
    mark("gather_m")
    momentum = host.to(device)
    grad = packed.to(device)
    mark("h2d_mg")
    if traced:
        keep, stages = device_trace(backend, weight, momentum, grad)
    else:
        if backend == "official":
            keep = update(weight, momentum, grad, backend="official", group=dist.group.WORLD,
                          global_rows=GLOBAL_ROWS, weight_step=STEP)
        else:
            keep = sinkhorn_momentum(weight, momentum, grad, STEP, GLOBAL_ROWS, dist.group.WORLD)
        torch.accelerator.synchronize()
        stages = {}
    mark("device_wall")
    host = momentum.cpu()
    mark("d2h_m")
    host_m.index_copy_(0, rows, host)
    mark("store_m")
    mask = keep.cpu()
    mark("d2h_mask")
    selected = mask.nonzero().flatten()
    mark("select")
    host = weight.cpu()
    mark("d2h_w")
    updated = host.view(torch.uint8).index_select(0, selected).view(torch.float8_e4m3fn)
    host_w.index_copy_(0, rows[selected], updated.bfloat16())
    mark("store_w")
    times["total"] = (prev - start) / 1e6
    checksum = digest(host, host_m.index_select(0, rows), mask, host_w.index_select(0, rows))
    return dict(wall_ms=times, event_ms=stages, selected=len(selected), digest=checksum)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[2:])
    if args.output.exists() or int(os.environ["WORLD_SIZE"]) != 4:
        parser.error("Expected a new output path and four ranks")
    collective = set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(collective)
    try:
        load_extension()
        set_ops_backend_config({"sinkhorn_momentum": "ascendc"})
        torch.manual_seed(1541 + dist.get_rank())
        n = 3_000_320
        host_w = torch.empty((n, WIDTH), dtype=torch.bfloat16, pin_memory=True)
        host_m = torch.zeros((n, WIDTH))
        order = torch.randperm(n)[:62207]
        cases = []
        for count in (10000, 39689, 62207):
            old = order[:count-1024].sort().values
            ids = order[count-2048:count].sort().values
            rows = order[:count].sort().values
            initial_w = (torch.randn(count, WIDTH) * 0.02).to(torch.float8_e4m3fn).bfloat16()
            initial_m = torch.randn(count, WIDTH) * 0.02
            initial_m[torch.searchsorted(rows, order[count-1024:count])] = 0
            values = torch.randn(len(ids), WIDTH)
            touched = torch.zeros(n, dtype=torch.bool)
            reference = None
            records = []
            for iteration in range(18):
                for backend in (["official", "ascendc"] if iteration % 2 == 0 else ["ascendc", "official"]):
                    host_w.index_copy_(0, rows, initial_w)
                    host_m.index_copy_(0, rows, initial_m)
                    touched.zero_()
                    touched[old] = True
                    dist.barrier()
                    torch.accelerator.synchronize()
                    result = replay(backend, host_w, host_m, old, ids, values, touched, iteration >= 10)
                    if reference is None:
                        reference = result["digest"]
                    if result.pop("digest") != reference:
                        raise RuntimeError(f"Different W/M/lookup/mask for {backend} count={count} run={iteration}")
                    if iteration >= 2:
                        records.append(dict(iteration=iteration, backend=backend, **result))
            cases.append(dict(rows=count, input_digest=digest(initial_w, initial_m, ids, values, rows),
                              output_digest=reference, records=records))
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, cases)
        if not dist.get_rank():
            report = dict(cards=visible_devices(), ranks=ranks, repeats=8, warmup=2, current=2048, new=1024,
                          global_rows=GLOBAL_ROWS, weight_step=STEP, passed=True)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
