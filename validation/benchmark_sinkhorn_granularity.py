"""Sweep G/M rows per copy in the five fused balance rounds; keep one VF per row."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

import torch
import torch.distributed as dist
import torch_npu
from benchmark_sinkhorn_backends import BLOCK, PHASES, PROFILES, ROWS, inputs, replay
from sinkhorn_ascendc import invoke_balance
from sinkhorn_update import RECIPE, TRANSFER_ROWS, WIDTH, update

VARIANTS = {f"{name}_{n}": (name, n) for n in TRANSFER_ROWS for name in ("tilelang", "ascendc")}


def check_tail(device, cores):
    """A partial batch after all cores have visited four full batches; compare before FP8."""
    from tile_kernels.engram import engram_sinkhorn_momentum_update, engram_sinkhorn_step
    from sinkhorn_tilelang_recompute import get_recompute_step_kernel

    beta, _, eps, _ = RECIPE
    n = cores * 4 * 256 + 19 + dist.get_rank() * 2
    rng = torch.Generator().manual_seed(921 + dist.get_rank())
    g = torch.randn(n, WIDTH, generator=rng).bfloat16().to(device)
    m = torch.randn(n, WIDTH, generator=rng).to(device)
    r = torch.rand(n, generator=rng)
    r[::7] = 0
    r = r.to(device)
    c = torch.rand(WIDTH, generator=rng).to(device)
    a = engram_sinkhorn_momentum_update(g.flatten(), m.flatten(), beta).view_as(m)
    expected = r.clone()
    norms, parts = engram_sinkhorn_step(a, expected, c, eps)
    checks = {}
    for key, (backend, rows) in VARIANTS.items():
        out = (r.clone(), torch.full_like(norms, float("nan")), torch.full_like(parts, float("nan")))
        if backend == "tilelang":
            step = get_recompute_step_kernel(WIDTH, eps, beta, cores, rows)
            step(g, m, out[0], c, out[1], out[2])
        else:
            invoke_balance(rows, cores, g, m, out[0], c, out[1], out[2])
        diffs = torch.stack([(x != y).sum() for x, y in zip(out, (expected, norms, parts), strict=True)])
        dist.all_reduce(diffs)
        checks[key] = diffs.tolist()
        if not dist.get_rank():
            print("tail", key, checks[key], flush=True)
        if any(checks[key]):
            raise AssertionError((key, checks[key]))
    return checks


def check_full(initial, variants, expected_count):
    """Check full-size outputs against the official path outside the timed region."""
    w, m, g = initial
    ref_w, ref_m = w.clone(), m.clone()
    ref_keep = update(ref_w.view(torch.float8_e4m3fn), ref_m, g, backend="official")
    counts = torch.stack([ref_keep.sum(), (ref_w != w).sum(), (~ref_m.isfinite()).sum(),
                          (~ref_w.view(torch.float8_e4m3fn).float().isfinite()).sum()])
    dist.all_reduce(counts)
    kept, moved, invalid_m, invalid_w = counts.tolist()
    if kept != expected_count or not moved or invalid_m or invalid_w:
        raise AssertionError(counts.tolist())
    diffs = {}
    for key in variants:
        backend, n = VARIANTS[key]
        out_w, out_m = w.clone(), m.clone()
        mask = update(out_w.view(torch.float8_e4m3fn), out_m, g, backend=backend, transfer_rows=n)
        errors = torch.stack([(ref_w != out_w).sum(), (ref_m != out_m).sum(), (ref_keep != mask).sum()])
        dist.all_reduce(errors)
        diffs[key] = errors.tolist()
        if any(diffs[key]):
            raise AssertionError((key, diffs[key]))
        del out_w, out_m, mask
    return dict(kept=kept, moved=moved, weight_momentum_mask_diff=diffs)


def run(profile, device, variants, args):
    world = dist.get_world_size()
    initial = inputs(profile, ROWS, device)
    hits, kept = (count * (ROWS // BLOCK) for count in PROFILES[profile])
    checks = check_full(initial, variants, kept * world)
    samples = {key: [] for key in variants}
    for i in range(-args.warmup, args.repeats):
        # Rotate the order so every variant runs equally often in every position.
        pos = i % len(variants)
        for key in variants[pos:] + variants[:pos]:
            name, rows = VARIANTS[key]
            times = replay(initial, name, transfer_rows=rows)
            if i >= 0:
                samples[key].append(times)
    per_rank = [None] * world
    dist.all_gather_object(per_rank, samples)
    metrics = {}
    for key in variants:
        steps = [[max(values) for values in zip(*parts, strict=True)]
                 for parts in zip(*(d[key] for d in per_rank), strict=True)]
        metrics[key] = {phase: [statistics.median(vals), sorted(vals)[math.ceil(len(vals) * .95) - 1]]
                        for phase, vals in zip(PHASES, zip(*steps, strict=True), strict=True)}
    return dict(profile=profile, hit_rows_per_rank=hits, kept_rows_per_rank=kept, checks=checks,
                summary=metrics, ranks=per_rank)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=36)
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=["history", "dense"])
    p.add_argument("--rows", nargs="+", type=int, choices=TRANSFER_ROWS, default=TRANSFER_ROWS)
    args = p.parse_args()
    variants = [k for k, (_, n) in VARIANTS.items() if n in args.rows]
    if args.output.exists() or args.warmup < 1 or args.repeats < 1 or args.repeats % len(variants):
        p.error("Use fresh output, positive warmup and repeats divisible by the number of variants")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        from tile_kernels.config import get_num_vec_cores
        cores = get_num_vec_cores()
        if cores != torch.npu.get_device_properties(device).cube_core_num * 2:
            raise AssertionError("Both backends must use the same core count")
        report = dict(cards=visible_devices(), world=dist.get_world_size(), device=torch.npu.get_device_name(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, recipe=RECIPE,
                      width=WIDTH, rows_per_rank=ROWS, cores=cores, buffers=4, rows_per_vf=1,
                      phases=PHASES, warmup=args.warmup, repeats=args.repeats, order=variants,
                      tail_r_norm_partial_diff=check_tail(device, cores), cases=[], passed=False)
        for profile in args.profiles:
            case = run(profile, device, variants, args)
            report["cases"].append(case)
            if not dist.get_rank():
                print(profile, {k: v["balance"] for k, v in case["summary"].items()}, flush=True)
                report["passed"] = len(report["cases"]) == len(args.profiles)
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
