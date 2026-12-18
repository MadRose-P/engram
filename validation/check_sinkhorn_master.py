"""Compare streamed FP32 masters with the official full-table CPU reference."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu

from deepseek_sinkhorn_reference import deepseek_step
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH, update_chunked


@torch.no_grad()
def compare(device):
    rank = dist.get_rank()
    lengths = [259, 515, 773, 256]
    if dist.get_world_size() != len(lengths):
        raise ValueError("Run with four ranks")
    start = sum(lengths[:rank])
    local = slice(start, start + lengths[rank])
    rng = torch.Generator().manual_seed(1541)
    shape = (sum(lengths), WIDTH)
    fp8 = torch.float8_e4m3fn
    beta, tau, eps, iterations = RECIPE
    recipe = SimpleNamespace(beta=beta, tau=tau, eps=eps, iterations=iterations, lr=.001, gamma=.18)
    weight = torch.randn(shape, generator=rng).mul_(.02).to(fp8).float()
    weight[0, :2] = torch.tensor([448., -448.])
    host = weight[local].clone().pin_memory()
    starting = host.clone()
    output = torch.empty_like(host, device=device, dtype=fp8)
    momentum = torch.zeros_like(weight)
    state = momentum[local].to(device)
    grad = torch.randn(shape, generator=rng).to(torch.bfloat16)
    grad[0, :2] = torch.tensor([-1., 1.])
    grad[1::7] = 0
    grad[:, -1] = 0
    samples = []
    for step in range(1, 17):
        # After two steps the active rows have only historical momentum.
        if step == 3:
            grad.zero_()
        weight, momentum, keep = deepseek_step(weight, momentum, grad, recipe, device="cpu")
        weight.clamp_(-448, 448)
        mask = update_chunked(output, state, grad[local].to(device), 256, "fused_prepare_writeback",
                              global_rows=sum(lengths), host_master=host)
        torch.npu.synchronize()
        actual = output.float().cpu()
        projected = host.to(fp8).float()
        reference = weight[local]
        # Distinct reduction orders may straddle a rounding boundary. Report
        # those separately from a mismatch with the actual stored master.
        err = (host - reference).abs()
        ref_diff = actual.ne(reference.to(fp8).float())
        local_metrics = dict(
            master_max_abs=float(err.max()),
            momentum_max_abs=float((state.cpu() - momentum[local]).abs().max()),
            mask_differences=int(mask.cpu().ne(keep[local]).sum()),
            projection_differences=int(actual.ne(projected).sum()),
            reference_fp8_differences=int(ref_diff.sum()),
            changed_rows=int(actual.ne(starting).any(dim=1).sum()),
            clipped_ok=rank != 0 or host[0, :2].equal(starting[0, :2]),
            finite=bool(host.isfinite().all() and state.isfinite().all()),
        )
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, local_metrics)
        metrics = {k: (max if k.endswith('_abs') else all if k in ('clipped_ok', 'finite') else sum)(
            r[k] for r in parts) for k in local_metrics}
        samples.append(dict(step=step, **metrics))
        if (metrics["master_max_abs"] > 1e-6 or metrics["momentum_max_abs"] > 1e-6
                or metrics["mask_differences"] or metrics["projection_differences"]
                or not metrics["clipped_ok"] or not metrics["finite"]):
            raise RuntimeError(samples[-1])
    if samples[-1]["changed_rows"] <= samples[0]["changed_rows"]:
        raise RuntimeError("Small updates did not accumulate")
    return dict(rows=lengths, chunk_rows=256, width=WIDTH, weight_step=WEIGHT_STEP,
                seed=1541, recipe=RECIPE, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        result = compare(device)
        if dist.get_rank() == 0:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(result["samples"][-1], flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
