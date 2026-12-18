"""Vary PTB depth, placement and batch; replay the first update with checkpoint scales."""
import argparse
import gc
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

from compare_sinkhorn_tilelang_training import train_step
from validate_sinkhorn_ptb import (
    RECIPE, WEIGHT_STEP, WIDTH, batches, build, checkpoint_arrays, corpus, replay_direction,
)


@torch.no_grad()
def measure(state, keep, checkpoint, source):
    indices = keep.cpu().nonzero().flatten()
    delta = replay_direction(state, indices) * WEIGHT_STEP
    weights, scales = checkpoint_arrays(checkpoint, source)
    selected = (indices + state.source_range[0]).numpy()
    fp8 = torch.float8_e4m3fn
    raw = torch.from_numpy(weights[selected]).view(fp8).float().view(-1, 8, 32)
    exponents = torch.from_numpy(scales[selected]).int() - 127
    scale = torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents).unsqueeze(-1)
    decoded = raw * scale
    unit_old = decoded.to(fp8).float()
    unit_new = (unit_old - delta.view_as(raw)).clamp(-448, 448).to(fp8).float()
    actual = state.weight.index_select(0, indices).view(fp8).float().view_as(raw)
    # Hold the direction and the original block scales fixed. Each format
    # starts at its own representable version of the same decoded checkpoint.
    scaled = raw - delta.view_as(raw) / scale
    scaled_new = scaled.clamp(-448, 448).to(fp8).float()
    if not scaled_new.isfinite().all() or not delta.isfinite().all():
        raise ArithmeticError("nonfinite projection")

    def changed(a, b):
        return int(a.ne(b).reshape(-1, WIDTH).any(dim=1).sum())

    return dict(layer=state.table.layer_id, kept=len(indices),
                max_delta=float(delta.abs().max()) if len(indices) else 0.,
                actual_rows=changed(actual, unit_old), unit_replay_rows=changed(unit_new, unit_old),
                replay_mismatch_elements=int(actual.ne(unit_new).sum()),
                block_rows=changed(scaled_new, raw), block_elements=int(scaled_new.ne(raw).sum()),
                block_clipped=int(scaled.abs().gt(448).sum()),
                source_scale_histogram={str(int(k)): int(v) for k, v in
                                        zip(*exponents.unique(return_counts=True), strict=True)})


def run(args, device, mesh, depth, layers, batch, train, vocab):
    args.batch = batch
    model, states, opt = build(args, vocab, device, mesh, depth=depth, layers=layers)
    ids = batches(train, batch, args.length, device, 1)[0][0]
    mode = "fused_prepare_writeback"
    loss, _, _, _, masks = train_step(model, states, opt, ids, mode, None, table_update=lambda s: s.update(mode))
    local = [measure(s, mask, args.checkpoint, src) for s, mask, src in zip(states, masks, (1, 14), strict=True)]
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, local)
    return dict(depth=depth, layers=layers, batch=batch, targets=batch * 4 * args.length,
                loss=loss, rows_per_rank=states[0].table.local_rows, ranks=parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(seed=1541, rows=3_000_000, length=128, row_counts=False)
    args = p.parse_args()
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("expected four ranks")
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, 'npu')
        vocab, splits = corpus(args.ptb)
        result = dict(seed=args.seed, recipe=RECIPE, weight_step=WEIGHT_STEP, width=WIDTH,
                      cards=visible_devices(), device=torch.npu.get_device_name(), cases=[],
                      train_sha256=hashlib.sha256((args.ptb / 'ptb.train.txt').read_bytes()).hexdigest())
        for depth, layers, batch in ((6, (1, 4), 4), (6, (1, 4), 16),
                                     (40, (1, 4), 4), (40, (1, 14), 4)):
            row = run(args, device, mesh, depth, layers, batch, splits['train'], vocab)
            result['cases'].append(row)
            if dist.get_rank() == 0:
                print(depth, layers, batch, row['loss'], flush=True)
                args.output.write_text(json.dumps(result, indent=2) + '\n')
            gc.collect()
            torch.npu.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
