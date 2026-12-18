"""Compare both writebacks on each real PTB gradient before committing the fused result."""
import argparse
import hashlib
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
import tilelang

from benchmark_sinkhorn_tilelang import update
from compare_sinkhorn_tilelang_training import train_step
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH, update_chunked
from validate_sinkhorn_ptb import batches, build, corpus


@torch.no_grad()
def compare_table(state, weight_step, records):
    """One shared gradient and independent copies of the same old W/M."""
    grad = state.gradient
    device = grad.device
    old = state.weight.to(device).view(torch.float8_e4m3fn)
    ref, fused = old.clone(), old.clone()
    m_ref = state.momentum.to(device)
    m_fused = m_ref.clone()
    expected = update(ref, m_ref, grad, RECIPE, weight_step=weight_step)
    actual = update_chunked(fused, m_fused, grad, 131_072, "fused_prepare_writeback",
                            weight_step=weight_step)

    # Keep comparisons out of the optimizer kernels. Count signed zeros as equal
    # for the activity test, but compare raw bytes between the two FP8 paths.
    totals = torch.zeros(7, dtype=torch.int64, device=device)
    for start in range(0, len(old), 131_072):
        sl = slice(start, start + 131_072)
        changed = ref[sl].float().ne(old[sl].float())
        rows = changed.any(dim=1)
        totals.add_(torch.stack((
            rows.sum(), changed.sum(), (rows & ~expected[sl]).sum(),
            ref[sl].view(torch.uint8).ne(fused[sl].view(torch.uint8)).sum(),
            m_ref[sl].ne(m_fused[sl]).sum(), expected[sl].ne(actual[sl]).sum(),
            (~ref[sl].float().isfinite()).sum() + (~m_ref[sl].isfinite()).sum(),
        )))
    dist.all_reduce(totals)
    values = totals.tolist()
    record = dict(layer=state.table.layer_id, changed_rows=values[0], changed_elements=values[1],
                  changes_outside_mask=values[2], weight_byte_diff=values[3],
                  momentum_element_diff=values[4], mask_row_diff=values[5], nonfinite=values[6])
    records.append(record)
    if any(values[2:]):
        raise RuntimeError(f"Mismatch before committing the table: {record}")

    state.weight.copy_(fused.view(torch.uint8), non_blocking=True)
    state.momentum.copy_(m_fused, non_blocking=True)
    kept = actual.cpu().nonzero().flatten()
    lookup = state.weight.index_select(0, kept).view(torch.float8_e4m3fn).float()
    state.table.weight.index_copy_(0, kept, lookup.to(torch.bfloat16))
    return actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False)
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("expected four ranks")
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps)
        model, states, opt = build(args, vocab, device, mesh)
        # Diagnostic coefficient from the previous first-step replay. Production
        # defaults and the model's AdamW learning rate are unchanged.
        weight_step = opt.param_groups[0]["lr"] * 5 * .18
        result = dict(seed=args.seed, steps=args.steps, ranks=dist.get_world_size(),
                      cards=visible_devices(), device=torch.npu.get_device_name(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__,
                      tilelang=tilelang.__version__, recipe=RECIPE, weight_step=weight_step,
                      default_weight_step=WEIGHT_STEP, rows_per_rank=states[0].table.local_rows,
                      width=WIDTH, targets_per_step=args.batch * args.length * 4,
                      train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                      records=[], passed=False)
        for step, (ids, _) in enumerate(train, 1):
            tables = []
            loss, *_ = train_step(model, states, opt, ids, "fused_prepare_writeback", None,
                                  table_update=lambda s: compare_table(s, weight_step, tables))
            result["records"].append(dict(step=step, loss_before_update=loss, tables=tables))
            if dist.get_rank() == 0:
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print(step, loss, [r["changed_rows"] for r in tables], flush=True)
        if not all(t["changed_rows"] > 0 for r in result["records"] for t in r["tables"]):
            raise RuntimeError("A table update did not exercise any numeric FP8 changes")
        result["passed"] = True
        if dist.get_rank() == 0:
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
