"""Replay a known FP8 disagreement and locate the first divergent intermediate."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import benchmark_sinkhorn_single as bench
import fsdp_deepseek as ds
from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum_triton as tr


@triton.jit
def _inspect(g, m, r, c, original, direction, result, step, N: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.arange(0, 256)
    offsets = row[:, None].to(tl.int64) * 256 + col[None, :]
    base = tr_candidate(g, m, offsets, row[:, None] < N, False)
    x = base * tl.load(r + row)[:, None] * tl.load(c + col)[None, :]
    y = x * (16.0 / (tl.sqrt(tl.sum(x * x, 1)) + 1.e-20))[:, None]
    w = tl.load(original + offsets).to(tl.float32)
    tl.store(direction + offsets, y)
    tl.store(result + offsets, tl.fma(y, -step, w))


tr_candidate = tr._candidate


def trace(name, packed):
    mod = ds if name == "ds" else tr
    original = mod._balance
    states = {}

    def balance(lengths, total, group, update):
        states["lengths"] = lengths.clone()
        i = 0

        def run(rows, cols):
            nonlocal i
            i += 1
            sums = update(rows, cols)
            states[f"r{i}"] = rows.clone()
            states[f"s{i}"] = sums.clone()
            return sums

        rows, cols, keep = original(lengths, total, group, run)
        states["cols"] = cols.clone()
        return rows, cols, keep

    with patch.object(mod, "_balance", balance):
        result = bench.full(packed, name, 0.0003)
    return states, result


def compare(a, b):
    return dict(count=int((a.view(torch.int32) != b.view(torch.int32)).sum()),
                max_abs=float((a - b).abs().max()))


def diagnose(n, seed):
    rank = dist.get_rank()
    packed = bench.inputs(n, seed + rank + n)
    w, m, g = packed
    a, (wd, md, kd) = trace("ds", packed)
    b, (wt, mt, kt) = trace("tr", packed)
    change = (wd != wt)
    stages = {k: compare(a[k], b[k]) for k in a}
    report = dict(n=n, seed=seed, weight=int(change.sum()), momentum=compare(md, mt),
                  keep=int((kd != kt).sum()), stages=stages, examples=[])
    base = ds.engram_sinkhorn_momentum_update(g.flatten(), m.clone().flatten(), 0.95).view_as(m)
    direction = ds.engram_sinkhorn_finalize(base, a["r5"], a["cols"], 1.e-20, 16.)
    td, raw = torch.empty_like(m), torch.empty_like(m)
    original = w.view(torch.float8_e4m3fn)
    _inspect[(n // 16,)](g, mt, b["r5"], b["cols"], original, td, raw, 0.0003, n)
    report["direction"] = compare(direction, td)
    cast = raw.clamp(-448., 448.).to(torch.float8_e4m3fn).view(torch.uint8)
    report["inspect_vs_production"] = int((cast != wt).sum())
    cross = w.clone().view(torch.float8_e4m3fn)
    tr._writeback[(n // 16,)](g, mt, a["r5"], a["cols"], cross, 0.0003, n, 16)
    report["tr_writeback_with_ds_scales"] = int((wd != cross.view(torch.uint8)).sum())
    for i, j in change.nonzero()[:6].cpu().tolist():
        before = float(original[i, j].float())
        ds_direction, tr_direction = float(direction[i, j]), float(td[i, j])
        step = float(torch.tensor(0.0003, dtype=torch.float32))
        report["examples"].append(dict(row=i, col=j, before=before, ds=float(wd.view(original.dtype)[i, j].float()),
                                       tr=float(wt.view(original.dtype)[i, j].float()), ds_direction=ds_direction,
                                       tr_direction=tr_direction, ds_fma32=float(torch.tensor(before-step*ds_direction)),
                                       tr_fma32=float(raw[i, j]), r=[[float(a[f"r{k}"][i]),float(b[f"r{k}"][i])]
                                       for k in range(1,6)], c=[float(a["cols"][j]),float(b["cols"][j])]))
    return report


if __name__ == "__main__":
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        samples = [diagnose(524288, 1541)]
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, samples)
        if dist.get_rank() == 0:
            Path(sys.argv[1]).write_text(json.dumps(dict(ranks=ranks), allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()
