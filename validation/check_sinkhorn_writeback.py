"""Check whether HBM update variants preserve subgroup, tail, FP8 and threshold semantics."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from benchmark_sinkhorn_tilelang import update
from sinkhorn_tilelang_update import RECIPE, sinkhorn_hbm_step_


@torch.no_grad()
def check_group(group, device):
    rank = dist.get_rank(group)
    # Different global sizes and input distributions also detect accidental world reductions.
    group_idx = dist.get_rank() // 2
    sizes = [259 + group_idx * 4, 277 + group_idx * 2]
    start = sum(sizes[:rank])
    generator = torch.Generator().manual_seed(4103 + group_idx)
    shape = (sum(sizes), 256)
    grad = torch.randn(shape, generator=generator).to(torch.bfloat16)
    state = torch.randn(shape, generator=generator)
    # Include every finite E4M3FN encoding, signed zeros and high saturating LR.
    encoded = torch.arange(256, dtype=torch.uint8)
    encoded[(encoded == 127) | (encoded == 255)] = 0
    weight = encoded.repeat(shape[0], 1).view(torch.float8_e4m3fn)
    grad[::13] = 0
    state[::13] = 0

    # Compare against 2-rank official kernels, preserving the same collective reduction tree.
    weight, state, grad = [t.narrow(0, start, sizes[rank]).to(device) for t in (weight, state, grad)]
    report = []
    for case in ("rounding", "threshold", "zero_columns", "empty_shard"):
        recipe = RECIPE
        w, m, g = weight, state, grad
        lr = 1024.0 if case == "rounding" else 0.001
        n = sizes[rank]
        total_rows = sum(sizes)
        if case == "threshold":
            recipe = (0.95, 1.0, 1e-20, 11)
            # FP32 perturbations place several rows on either side of the global threshold.
            g = torch.ones_like(grad)
            m = (state * 2e-6 + 1).contiguous()
        if case == "zero_columns":
            g, m = grad.clone(), state.clone()
            g[:, ::2] = 0
            m[:, ::2] = 0
        if case == "empty_shard":
            n = sizes[0] if rank == 0 else 0
            total_rows = sizes[0]
            w, m, g = weight[:n], state[:n], grad[:n]
        # The official baseline has an undefined repeated division on zero columns.
        # This control fixes those columns to zero before the next iteration.
        # Pad empty ranks for the official backend's empty-partial reduction.
        pw, pm, pg = w.clone(), m.clone(), g.clone()
        if n == 0:
            pw, pm, pg = [t.new_zeros((16, 256)) for t in (w, m, g)]
        ref_keep = update(pw, pm, pg, recipe, group=group, global_rows=total_rows,
                          weight_step=lr * 0.18, guard_zero_cols=True)[:n]
        for fused_prepare in (False, True):
            cw, cm = w.clone(), m.clone()
            keep = sinkhorn_hbm_step_(cw, cm, g, shard_group=group, global_rows=total_rows,
                                      lr=lr, gamma=0.18, beta=recipe[0], tau=recipe[1], eps=recipe[2],
                                      iterations=recipe[3], fuse_prepare=fused_prepare)
            stats = torch.stack(((cw.view(torch.uint8) != pw[:n].view(torch.uint8)).sum(),
                                 (cm != pm[:n]).sum(), (keep != ref_keep).sum(),
                                 (~cw.float().isfinite()).sum(), ref_keep.sum()))
            dist.all_reduce(stats, group=group)
            wdiff, mdiff, kdiff, invalid, kept = stats.tolist()
            report.append(dict(case=case, fuse_prepare=fused_prepare, global_rows=total_rows, kept=kept,
                               weight_diff_bytes=wdiff, momentum_diff_elements=mdiff,
                               mask_diff_rows=kdiff, nonfinite_weights=invalid))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("the subgroup test expects four processes")
        groups = [dist.new_group(ranks=ranks) for ranks in ([0, 1], [2, 3])]
        rank = dist.get_rank()
        results = check_group(groups[rank // 2], device)
        # Each pair retains its own independently generated input.
        aggregated = [None] * 4
        dist.all_gather_object(aggregated, results)
        if rank == 0:
            args.output.write_text(json.dumps(aggregated[::2], indent=2) + "\n")
            print(args.output, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
