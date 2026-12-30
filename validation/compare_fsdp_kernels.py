"""Compare packed NPU updates against DeepSeek using identical input tensors on each rank."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist

from fsdp_turbo.ops.sinkhorn_momentum.sinkhorn_momentum_triton import sinkhorn_momentum_triton
from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_ascendc import sinkhorn_momentum_ascendc
from sinkhorn_update import update


def official(w, m, g, step, logical, group):
    return update(w, m, g, backend="official", weight_step=step, global_rows=logical, group=group)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", default=[0, 1, 15, 16, 17, 75, 255, 256, 257, 1794, 9870, 71299])
    args = p.parse_args()
    backend = set_accelerator_compatible()
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(rank)
    dist.init_process_group(backend)
    group = dist.group.WORLD
    device = torch.accelerator.current_accelerator()
    funcs = [official, sinkhorn_momentum_triton, sinkhorn_momentum_ascendc]
    results = []
    try:
        for size in args.rows:
            n = size if size or not rank else 17
            rng = torch.Generator().manual_seed(2847 + rank)
            g = torch.randn(n, 256, generator=rng).bfloat16()
            m = torch.randn(n, 256, generator=rng).mul_(0.02)
            w = torch.randn(n, 256, generator=rng).mul_(0.02).to(torch.float8_e4m3fn)
            g[::128] = 0
            m[::256] = 0
            g[:, 0] = m[:, 0] = 0
            initial = w.view(torch.uint8).to(device), m.to(device), g.to(device)
            row = dict(size=size, rank=rank, n=n, errors={}, times_ms={})
            for trial in range(args.repeats + 1):
                order = funcs[trial % 3:] + funcs[:trial % 3]
                for fn in order:
                    weight, state, grad = initial
                    weight = weight.clone().view(torch.float8_e4m3fn)
                    state = state.clone()
                    torch.accelerator.synchronize()
                    dist.barrier()
                    torch.accelerator.synchronize()
                    start = perf_counter_ns()
                    keep = fn(weight, state, grad, 0.0003, 384006168, group)
                    torch.accelerator.synchronize()
                    ms = (perf_counter_ns() - start) / 1e6
                    name = fn.__name__
                    if trial:
                        row["times_ms"].setdefault(name, []).append(ms)
                    elif fn is official:
                        w0, m0, k0 = weight.cpu(), state.cpu(), keep.cpu()
                    else:
                        w1, m1, k1 = weight.cpu(), state.cpu(), keep.cpu()
                        diff = (w0.float() - w1.float()).abs()
                        row["errors"][name] = dict(
                            weights=int((w0.view(torch.uint8) != w1.view(torch.uint8)).sum()),
                            momentum=int((m0.view(torch.int32) != m1.view(torch.int32)).sum()),
                            mask=int((k0 != k1).sum()), max_weight=float(diff.max()) if n else 0,
                            max_momentum=float((m0 - m1).abs().max()) if n else 0,
                        )
            results.append(row)
            print(rank, n, row["errors"], flush=True)
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, results)
        if rank == 0:
            args.output.write_text(json.dumps(gathered, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
