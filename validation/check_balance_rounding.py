"""Locate a rounding boundary using identical A, finalize and weight adapters."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram import (engram_sinkhorn_finalize, engram_sinkhorn_momentum_update,
                                engram_sinkhorn_step, engram_sinkhorn_step_reduce)

from benchmark_dynamic_balance import STEP, full, inputs, select
import sinkhorn_ascendc as ac
from sinkhorn_tilelang_recompute import get_direction_update_kernel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == 4
        rank = dist.get_rank()
        n = 71299
        initial = inputs(n, 2847 + rank)
        select(args.candidate.resolve())
        w, m, g = initial
        ref = full(initial, "official", 384006168)
        actual = full(initial, "equal16", 384006168)
        changed = (ref[0] != actual[0]).nonzero().cpu().tolist()
        cores = get_num_vec_cores()
        m = m.clone()
        a = engram_sinkhorn_momentum_update(g.flatten(), m.flatten(), 0.95).view_as(m)
        reports = []
        for name, target in (("official", ref), ("equal16", actual)):
            r = target[2].float()
            c = m.new_ones(256)
            partial = m.new_empty((cores,256))
            norms = m.new_empty(n)
            sums = m.new_empty(256)
            for _ in range(5):
                if name == "official":
                    norms, partial = engram_sinkhorn_step(a, r, c, 1e-20)
                    engram_sinkhorn_step_reduce(partial, sums)
                else:
                    ac.invoke(1, cores, n, g, m, r, c, norms, partial, None)
                    ac.invoke(3, cores, n, None, None, None, sums, None, partial, None)
                dist.all_reduce(sums)
                c.div_(sums.sqrt().add_(1e-20)).masked_fill_(sums <= 0, 0)
            direction = engram_sinkhorn_finalize(a, r, c, 1e-20, 16.)
            dest = w.clone().view(torch.float8_e4m3fn)
            get_direction_update_kernel(256, cores)(direction, dest, -STEP)
            assert torch.equal(dest.view(torch.uint8), target[0])
            for i, j in changed:
                old = w[i,j].cpu().view(torch.float8_e4m3fn).float()
                d = direction[i,j].cpu()
                new = old.add(d, alpha=-STEP)
                reports.append(dict(rank=rank, row=i, col=j, name=name, before=old.item(),
                                    r=r[i].item(), c=c[j].item(), direction=d.item(),
                                    fp32=new.item(), stored=dest.view(torch.uint8)[i,j].cpu().view(torch.float8_e4m3fn).float().item()))
        all_checks = [None]*4
        dist.all_gather_object(all_checks, reports)
        if rank == 0:
            args.output.write_text(json.dumps(all_checks, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
