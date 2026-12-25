"""Check the new official adapter, both implementations and the previous numerical oracle."""
import argparse
import json
import os
from pathlib import Path
import sys

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

import torch
import torch.distributed as dist
import torch_npu

from sinkhorn_ascendc import invoke
from sinkhorn_update import BACKENDS, FUSED_TRANSFER_ROWS, RECIPE, WIDTH, update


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
    for backend in ("tilelang", "ascendc"):
        out = (r.clone(), torch.full_like(norms, float("nan")), torch.full_like(parts, float("nan")))
        if backend == "tilelang":
            step = get_recompute_step_kernel(WIDTH, eps, beta, cores)
            step(g, m, out[0], c, out[1], out[2])
        else:
            invoke(1, cores, n, g, m, out[0], c, out[1], out[2], None)
        diffs = torch.stack([(x != y).sum() for x, y in zip(out, (expected, norms, parts), strict=True)])
        dist.all_reduce(diffs)
        checks[backend] = diffs.tolist()
        if any(checks[backend]):
            raise AssertionError((backend, checks[backend]))
    return checks


def check(device, group):
    from benchmark_sinkhorn_tilelang import update as oracle
    rank = dist.get_rank(group)
    seed = 1943 + dist.get_rank()
    report = []
    for name in ("dense", "threshold", "equal", "saturation", "zero_columns", "all_zero", "empty_owner"):
        n = 259 + rank * 23 if name != "dense" else 32768
        if name == "empty_owner" and rank:
            n = 0
        total = torch.tensor([n], device=device)
        dist.all_reduce(total, group=group)
        recipe = (0.95, 1., 1e-20, 11) if name in ("threshold", "equal") else RECIPE
        step = 184.32 if name == "saturation" else 0.00045
        rng = torch.Generator().manual_seed(seed)
        g = torch.randn(n, 256, generator=rng).bfloat16()
        m = torch.randn(n, 256, generator=rng)
        g[::13] = m[::13] = 0
        if name == "threshold":
            g.fill_(1.)
            m = 1 + m * 2.e-6
        if name == "equal":
            g.zero_()
            m.zero_()
            m[:, 0] = 1.0 / (0.95 * 0.95)
        if name == "zero_columns":
            g[:, ::2] = m[:, ::2] = 0
        if name == "all_zero":
            g.zero_()
            m.zero_()
        w = torch.arange(256, dtype=torch.uint8)
        w[[127, 255]] = 0
        w = w.repeat(n, 1).view(torch.float8_e4m3fn)
        w, m, g = (t.to(device) for t in (w, m, g))
        ref_w, ref_m = w.clone(), m.clone()
        if not n:
            ref_w, ref_m = w.new_zeros((16, 256)), m.new_zeros((16, 256))
        ref_mask = oracle(ref_w, ref_m, g if n else g.new_zeros((16, 256)), recipe, group=group,
                          global_rows=int(total), weight_step=step, guard_zero_cols=True)[:n]
        for backend in BACKENDS:
            cw, cm = w.clone(), m.clone()
            mask = update(cw, cm, g, backend=backend, group=group, global_rows=int(total),
                          weight_step=step, tau=recipe[1])
            stats = torch.stack([(cw.view(torch.uint8) != ref_w[:n].view(torch.uint8)).sum(),
                                 (cm != ref_m[:n]).sum(), (mask != ref_mask).sum(),
                                 (~cw.float().isfinite()).sum(), mask.sum(), (cw.float() != w.float()).sum()])
            dist.all_reduce(stats, group=group)
            diff = stats.tolist()
            if rank == 0:
                print(name, backend, diff, flush=True)
            if any(diff[:4]) or (name in ("all_zero", "equal") and diff[4]) or (name == "saturation" and not diff[5]):
                raise AssertionError((name, backend, diff))
            report.append(dict(case=name, backend=backend, rows=int(total), weight_diff=diff[0],
                               momentum_diff=diff[1], mask_diff=diff[2], invalid=diff[3],
                               kept=diff[4], movements=diff[5]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        dist.barrier()
        torch.npu.synchronize()
        from tile_kernels.config import get_num_vec_cores
        tail = check_tail(device, get_num_vec_cores())
        world = dist.get_world_size()
        group = None
        if world == 4:
            group = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])][dist.get_rank() // 2]
        output = [None] * world
        dist.all_gather_object(output, check(device, group))
        if not dist.get_rank():
            report = dict(cards=visible_devices(), fused_transfer_rows=FUSED_TRANSFER_ROWS,
                          buffers=4, rows_per_vf=16, norms_per_vector=16,
                          tail_r_norm_partial_diff=tail,
                          checks=output[::2] if group else output[:1], passed=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
