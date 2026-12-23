"""Audit archived rank-0 update windows and verify the proposed VP math on CPU/Gloo."""
import argparse
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from zipfile import ZipFile

import torch
import torch.distributed as dist
from torch.multiprocessing import start_processes

ROOT = Path(__file__).resolve().parent
WIDTH = 256
EPS = 1e-20


def trace_windows():
    """Bound each layer by compute tasks, not by asynchronous Python launch timestamps."""
    sources = {2: "focus-20261222/mindstudio-layer.zip", 4: "mindstudio-ptb-pipe-20261218.zip"}
    windows = []
    for size, filename in sources.items():
        with ZipFile(ROOT / "profiling" / filename) as bundle:
            for path in sorted(bundle.namelist()):
                if not path.endswith("ascend_pytorch_profiler_0.db"):
                    continue
                db = sqlite3.connect(":memory:")
                db.deserialize(bundle.read(path))
                tasks = db.execute("""
                    SELECT t.startNs, t.endNs, t.taskId, t.streamId, s.value
                    FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
                    JOIN STRING_IDS s ON s.id=c.name ORDER BY t.startNs
                """).fetchall()
                starts = [i for i, row in enumerate(tasks) if row[4] in
                          ("momentum_norm_kernel", "engram_sinkhorn_momentum_kernel_asc_kernel")]
                layers = [1, 4] if size == 4 else [1]
                for idx, layer in zip(starts, layers, strict=True):
                    fused = tasks[idx][4] == "momentum_norm_kernel"
                    finish = "writeback_kernel" if fused else "engram_sinkhorn_finalize_kernel_asc_kernel"
                    final = next(i for i in range(idx, len(tasks)) if tasks[i][4] == finish)
                    end = final if fused else final + 4
                    if not fused and [r[4].split("_")[0] for r in tasks[final + 1:end + 1]] != [
                            "aclnnInplaceCopy", "aclnnSub", "aclnnClamp", "aclnnInplaceCopy"]:
                        raise ValueError("Unknown writeback layout")
                    start_ns, stop_ns = tasks[idx][0], tasks[end][1]
                    stream = tasks[idx][3]
                    if {r[3] for r in tasks[idx:end + 1]} != {stream}:
                        raise ValueError("Unexpected overlapping stream")
                    ops = db.execute("""
                        SELECT count, rankSize, endNs-startNs FROM COMMUNICATION_OP c
                        JOIN STRING_IDS s ON s.id=c.opType
                        WHERE startNs>=? AND endNs<=? AND lower(s.value) LIKE '%allreduce%' ORDER BY startNs
                    """, (start_ns, stop_ns)).fetchall()
                    if [(n, p) for n, p, _ in ops] != [(1, size)] + [(WIDTH, size)] * 5:
                        raise ValueError("Unexpected collective order or VP size")
                    waits = db.execute("""
                        SELECT endNs-startNs FROM TASK t JOIN STRING_IDS s ON s.id=t.taskType
                        WHERE streamId=? AND startNs>=? AND endNs<=? AND s.value='EVENT WAIT' ORDER BY startNs
                    """, (stream, start_ns, stop_ns)).fetchall()
                    step_name = "recompute_step_kernel_kernel" if fused else "engram_sinkhorn_step_kernel_asc_kernel"
                    steps = [i for i in range(idx, end) if tasks[i][4] == step_name]
                    if len(waits) != 6 or len(steps) != 5:
                        raise ValueError("Expected six waits and five normalization steps")
                    windows.append(dict(archive=filename, ranks=size, layer=layer, mode=path.split("/")[0],
                                        stream=stream, task_ids=[tasks[idx][2], tasks[end][2]],
                                        span_ms=(stop_ns - start_ns) / 1e6,
                                        prepare_ms=(tasks[steps[0] - 1][1] - start_ns) / 1e6,
                                        balance_ms=(tasks[final - 1][1] - tasks[steps[0]][0]) / 1e6,
                                        writeback_ms=(stop_ns - tasks[final][0]) / 1e6,
                                        allreduce_us=[t / 1e3 for _, _, t in ops],
                                        wait_us=[w[0] / 1e3 for w in waits]))
                db.close()
    return windows


def logical_step(weight, momentum, grad, tau):
    """Full-table oracle: normalize the matrix itself instead of carrying scale vectors."""
    momentum = momentum * .95 + grad.float() * .05
    values = momentum * .95 + grad.float() * .05
    lengths = values.norm(dim=1)
    keep = lengths > tau * lengths.mean()
    values[~keep] = 0
    for i in range(11):
        values = values / (values.norm(dim=1 - i % 2, keepdim=True) + EPS)
    output = (weight.float() - (.00018 * math.sqrt(WIDTH)) * values).clamp(-448, 448)
    return output.to(torch.float8_e4m3fn), momentum, keep, values


def sharded_step(weight, momentum, grad, valid, total, tau):
    """Carry only local scales across rounds; SUM excludes the padded suffix."""
    sums = []

    def reduce(value):
        sums.append(value.numel())
        dist.all_reduce(value)
        return value

    x = grad[:valid].float() * .05
    momentum[:valid].mul_(.95).add_(x)
    updated = momentum[:valid]
    lengths = (updated * .95 + x).norm(dim=1)
    keep = lengths > reduce(lengths.sum()) / total * tau
    rows = keep.float()
    cols = torch.ones(WIDTH)
    for _ in range(5):
        values = rows[:, None] * (updated * .95 + x) * cols
        rows.div_(values.norm(dim=1) + EPS)
        values = rows[:, None] * (updated * .95 + x) * cols
        squares = reduce(values.square().sum(0))
        cols = torch.where(squares > 0, cols / (squares.sqrt() + EPS), 0.)
    values = rows[:, None] * (updated * .95 + x) * cols
    values = values / (values.norm(dim=1, keepdim=True) + EPS)
    new = weight[:valid].float() - (.00018 * math.sqrt(WIDTH)) * values
    weight[:valid].copy_(new.clamp(-448, 448).to(weight.dtype))
    if sums != [1] + [WIDTH] * 5:
        raise ValueError("Incorrect collective schedule")
    return keep, values


def verify_shards(rank, size, tmp):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{tmp}/init-{size}", rank=rank, world_size=size)
    try:
        records = []
        for case in ("uneven", "zero_columns", "threshold_tie", "no_new_grad", "empty_owner", "all_zero",
                     "fp8_crossing", "live_history"):
            total = 2 if case == "empty_owner" else 37
            capacity = math.ceil(total / size)
            start = rank * capacity
            stop = min(total, start + capacity)
            valid = max(0, stop - start)
            gen = torch.Generator().manual_seed(1541)
            weight = (torch.randn((total, WIDTH), generator=gen) * .003).to(torch.float8_e4m3fn)
            momentum = torch.randn((total, WIDTH), generator=gen)
            grad = torch.randn((total, WIDTH), generator=gen).bfloat16()
            tau = .001
            if case == "zero_columns":
                grad[:, ::2] = 0
                momentum[:, ::2] = 0
            elif case == "threshold_tie":
                tau = 1.
                grad.fill_(1)
                momentum.fill_(1)
            elif case in ("no_new_grad", "all_zero"):
                grad.zero_()
                if case == "all_zero":
                    momentum.zero_()
            elif case in ("fp8_crossing", "live_history"):
                # A one-column direction is large enough to cross an FP8 rounding boundary.
                grad.zero_()
                momentum.zero_()
                momentum[::2, 0] = 1.
                if case == "fp8_crossing":
                    weight.fill_(0.015625)
            expected_w, expected_m, expected_mask, expected_dir = logical_step(weight, momentum, grad, tau)
            if case == "threshold_tie" and expected_mask.any():
                raise AssertionError("Ties must not pass")
            if case == "no_new_grad" and not expected_mask.all():
                raise AssertionError("History-only rows must participate")

            def pad(tensor):
                local = torch.full((capacity + 2, WIDTH), 3.).to(tensor.dtype)
                local[:valid].copy_(tensor[start:stop])
                return local

            w, m, g = map(pad, (weight, momentum, grad))
            old_g = g.clone()
            mask, direction = sharded_step(w, m, g, valid, total, tau)
            error = (direction - expected_dir[start:stop]).abs()
            stats = torch.tensor([
                (mask != expected_mask[start:stop]).sum().item(),
                (w[:valid].view(torch.uint8) != expected_w[start:stop].view(torch.uint8)).sum().item(),
                (m[:valid] != expected_m[start:stop]).sum().item(),
                int((w[valid:].float() != 3).any() or (m[valid:] != 3).any() or not torch.equal(g, old_g)),
                (~direction.isfinite()).sum().item(), mask.sum().item(), int(valid == 0),
                (w[:valid].float() != weight[start:stop].float()).sum().item(),
            ], dtype=torch.int64)
            dist.all_reduce(stats)
            worst = error.max() if valid else torch.zeros(())
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
            if stats[:5].any() or worst.item() > 1e-5:
                raise AssertionError((case, size, stats.tolist(), worst.item()))
            if case in ("fp8_crossing", "live_history") and stats[7].item() == 0:
                raise AssertionError("Missing numeric weight changes")
            records.append(dict(case=case, ranks=size, rows=total, empty_owners=stats[6].item(),
                                kept=stats[5].item(), changed=stats[7].item(), max_abs_normalized=worst.item(),
                                mask_diff=stats[0].item(), weight_diff=stats[1].item(), momentum_diff=stats[2].item(),
                                padding_or_grad_changed=stats[3].item(), nonfinite=stats[4].item()))
        if rank == 0:
            (tmp / f"{size}.json").write_text(json.dumps(records))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = dict(traces=trace_windows(), cpu_gloo=[])
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for size in (1, 2, 4):
            start_processes(verify_shards, args=(size, tmp), nprocs=size, start_method="fork")
            evidence["cpu_gloo"].extend(json.loads((tmp / f"{size}.json").read_text()))
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
