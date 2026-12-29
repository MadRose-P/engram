"""Three-way replay of a packed Sinkhorn step and the local normalization kernels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns, strftime

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
import torch_npu
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram import engram_sinkhorn_momentum_update, engram_sinkhorn_step, engram_sinkhorn_step_reduce
from sinkhorn_update import update
import sinkhorn_ascendc as ac

STEP = 0.0003
SIZES = (1794, 9870, 71299, 86933)
NAMES = ("official", "ref256", "candidate_run")


def select(path):
    os.environ["ENGRAM_ASCENDC_LIB"] = str(path)
    ac.library.cache_clear()
    return ac.library()


def inputs(n, seed):
    rng = torch.Generator().manual_seed(seed)
    g = torch.randn(n, 256, generator=rng).bfloat16()
    m = torch.randn(n, 256, generator=rng).mul_(0.02)
    w = torch.randn(n, 256, generator=rng).mul_(0.02).to(torch.float8_e4m3fn)
    g[::128] = 0
    m[::256] = 0
    if n:
        g[:, 0] = 0
        m[:, 0] = 0
    return w.view(torch.uint8).npu(), m.npu(), g.npu()


def rotated(i):
    names = NAMES if (i // 3) % 2 == 0 else NAMES[::-1]
    return names[i % 3:] + names[:i % 3]


def full(initial, name, logical, marks=None, step=STEP):
    w, m, g = initial
    w = w.clone().view(torch.float8_e4m3fn)
    m = m.clone()
    if marks:
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter_ns()
        marks[0].record()
    keep = update(w, m, g, backend="official" if name == "official" else "ascendc",
                  global_rows=logical, weight_step=step)
    if marks:
        marks[1].record()
        marks[1].synchronize()
        return [(perf_counter_ns() - start) / 1e6, marks[0].elapsed_time(marks[1])]
    return w.view(torch.uint8), m, keep


def compare(ref, trial, before):
    rw, rm, rk = ref
    w, m, keep = trial
    delta = (w.view(torch.float8_e4m3fn).float() - rw.view(torch.float8_e4m3fn).float()).abs()
    assert torch.isfinite(delta).all() and torch.isfinite(m).all()
    counts = (int((rw != w).sum()), int((rm.view(torch.int32) != m.view(torch.int32)).sum()),
              int((rk != keep).sum()), int((rw != before).sum()))
    return [*counts, float(delta.max()) if len(w) else 0.0]


def correctness(initial, libs, logical, step=STEP):
    checks = {}
    ref = full(initial, "official", logical, step=step)
    for name in NAMES[1:]:
        select(libs[name])
        checks[name] = compare(ref, full(initial, name, logical, step=step), initial[0])
    return checks


def round_check(initial, libs):
    _, old, g = initial
    n, cores = len(g), get_num_vec_cores()
    m = old.clone()
    base = engram_sinkhorn_momentum_update(g.flatten(), m.flatten(), 0.95).view_as(m)
    out = {}
    baseline = []
    for name in NAMES:
        if name != "official":
            select(libs[name])
        r = m.new_ones(n)
        r[::256] = 0
        c = m.new_ones(256)
        norms = m.new_empty(n)
        partial = m.new_empty((cores, 256))
        sums = m.new_empty(256)
        out[name] = []
        for i in range(5):
            if name == "official":
                norms, partial = engram_sinkhorn_step(base, r, c, 1e-20)
                engram_sinkhorn_step_reduce(partial, sums)
            else:
                ac.invoke(1, cores, n, g, m, r, c, norms, partial, None)
                ac.invoke(3, cores, n, None, None, None, sums, None, partial, None)
            dist.all_reduce(sums)
            c.div_(sums.sqrt().add_(1e-20)).masked_fill_(sums <= 0, 0)
            if name == "official":
                baseline.append([v.clone() for v in (r, c, sums)])
            out[name].append([float(((v - ref).abs() / ref.abs().clamp_min(1e-20)).max())
                              for v, ref in zip((r, c, sums), baseline[i])])
    return out


def local(initial, libs, repeats):
    # Time exactly the row kernel + on-card column reduction with buffers already allocated.
    # The five real rounds and VP sums are measured separately by full().
    from tile_kernels.engram.engram_sinkhorn_asc import (
        get_engram_sinkhorn_step_kernel_asc, get_engram_sinkhorn_step_reduce_kernel_asc)
    _, old, g = initial
    n, cores = len(g), get_num_vec_cores()
    m = old.clone()
    base = engram_sinkhorn_momentum_update(g.flatten(), m.flatten(), 0.95).view_as(m)
    step = get_engram_sinkhorn_step_kernel_asc(256, 1.e-20, cores)
    reduce = get_engram_sinkhorn_step_reduce_kernel_asc(256, cores, cores)
    scales = m.new_ones((20, n))
    scales[:, ::256] = 0
    c = m.new_ones(256)
    partial = m.new_empty((cores, 256))
    norms = m.new_empty(n)
    sums = m.new_empty(256)
    graphs = {}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    for name in NAMES:
        if name != "official":
            select(libs[name])

        def run(r):
            if name == "official":
                step(base, r, c, norms, partial)
                reduce(partial, sums)
            else:
                ac.invoke(1, cores, n, g, m, r, c, norms, partial, None)
                ac.invoke(3, cores, n, None, None, None, sums, None, partial, None)

        with torch.npu.stream(stream):
            run(scales[0])
            run(scales[1])
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for r in scales.unbind():
                run(r)
        graphs[name] = graph
    stats = {}
    ref = None
    for name in NAMES:
        scales.fill_(1)
        scales[:, ::256] = 0
        sums.zero_()
        norms.zero_()
        graphs[name].replay()
        torch.npu.synchronize()
        r = scales[-1]
        assert torch.equal(scales[0], r)
        if ref is None:
            ref = [v.clone() for v in (r, norms, sums)]
        assert float(sums.max()) > 0
        stats[name] = [float((x - y).abs().max()) for x, y in zip((r, norms, sums), ref)]
    timing = {k: [] for k in NAMES}
    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    for it in range(-3, repeats):
        for name in rotated(it):
            scales.fill_(1)
            scales[:, ::256] = 0
            torch.npu.synchronize()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if it >= 0:
                timing[name].append(start.elapsed_time(end) * 1000 / len(scales))
    return dict(pair_us=timing, one_round_abs=stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1541)
    args = p.parse_args(sys.argv[2:])
    if args.output.exists():
        p.error("Use a fresh output file")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        libs = dict(ref256=args.baseline.resolve(), candidate_run=args.candidate.resolve())
        # Keep both libraries alive while captured streams refer to their kernels.
        handles = [select(v) for v in libs.values()]
        assert handles[0]._handle != handles[1]._handle
        records = []
        capture = os.getenv("TASK_QUEUE_ENABLE") == "1"
        if rank == 0:
            print(strftime("%H:%M:%S"), "begin", flush=True)
        for n in SIZES:
            logical = 12_000_000 if n == 1794 else 384_006_168
            initial = inputs(n, args.seed + rank)
            checks = correctness(initial, libs, logical)
            bench = local(initial, libs, 36) if capture else {}
            rounds = round_check(initial, libs)
            elapsed = {k: [] for k in NAMES}
            marks = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            for i in range(-6, 36):
                for name in rotated(i):
                    if name != "official":
                        select(libs[name])
                    times = full(initial, name, logical, marks)
                    if i >= 0:
                        elapsed[name].append(times)
            records.append(dict(n=n, checks=checks, full_ms=elapsed, rounds=rounds, **bench))
            if rank == 0:
                print(strftime("%H:%M:%S"), "measured", n, flush=True)
        edges = []
        for n in (0, 1, 15, 16, 17, 255, 256, 257, 1023, 1024, 1025, 16383, 16384, 16385):
            rows = n if n or rank == 0 else 17
            edges.append([rows, correctness(inputs(rows, 777 + rank), libs, 12_000_000)])
        stress = []
        if not capture:
            for j in range(12):
                count = SIZES[j % 4]
                sample = inputs(count, args.seed + 10 + 8*j + rank)
                lr = (0.00003, 0.00018, STEP)[j // 4]
                stress.append([count, lr, correctness(sample, libs, 384_006_168, lr)])
        ranks = [None] * world
        dist.all_gather_object(ranks, dict(cases=records, edges=edges, stress=stress))
        if rank == 0:
            args.output.write_text(json.dumps(dict(cards=visible_devices(), ranks=ranks,
                                                  cores=get_num_vec_cores(), seed=args.seed,
                                                  queue=os.getenv("TASK_QUEUE_ENABLE"),
                                                  libraries={k: hashlib.sha256(v.read_bytes()).hexdigest()
                                                             for k, v in libs.items()}), allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
