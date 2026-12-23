"""Untimed PTB diagnostics: compare three real writebacks or locate inter-table waits."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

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
from compare_sinkhorn_placement import CASES, build_case, gather
from compare_sinkhorn_tilelang_training import train_step
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH, update_chunked
from validate_sinkhorn_ptb import batches, corpus, digest


def check_writeback(state, case, step, tables):
    """Use the actual resident/host path, including the host lookup commit."""
    host = case == "fused_ddr"
    old = state.weight.cpu().clone() if host else state.weight.cpu()
    record = dict(layer=state.table.layer_id if host else state.layer_id,
                  old_weight=digest(old), gradient=digest(state.gradient))

    def before_cast(weight, value, mask):
        # Inspect the actual FP32 subtraction, without replaying normalization.
        rows = elements = 0
        max_delta = 0.
        for sl in range(0, len(weight), 65536):
            block = slice(sl, sl + 65536)
            delta = value[block] - weight[block].float()
            moved = delta.ne(0)
            rows += int(moved.any(dim=1).sum())
            elements += int(moved.sum())
            max_delta = max(max_delta, float(delta.abs().max()))
        if not value.isfinite().all() or rows != int(mask.sum()):
            raise RuntimeError("Expected a finite FP32 change on each kept row in this PTB probe")
        record["before_fp8"] = dict(rows=rows, elements=elements, max_abs_delta=max_delta)

    if host:
        mask = state.update(CASES[case], weight_step=step)
    else:
        args = state.weight.view(torch.float8_e4m3fn), state.momentum, state.gradient
        if case == "official_hbm":
            mask = update(*args, RECIPE, weight_step=step, before_cast=before_cast)
        else:
            mask = update_chunked(*args, 131072, CASES[case], weight_step=step)
    current, keep = state.weight.cpu(), mask.cpu()
    record.update(weight=digest(current), momentum=digest(state.momentum), mask=digest(keep),
                  kept=int(keep.sum()), changed_rows=0, changed_elements=0, changed_bytes=0)
    for start in range(0, len(old), 65536):
        block = slice(start, start + 65536)
        prev, new = old[block], current[block]
        values = new.view(torch.float8_e4m3fn).float()
        changed = prev.view(torch.float8_e4m3fn).float().ne(values)
        changed_rows = changed.any(dim=1)
        if (changed_rows & ~keep[block]).any() or not values.isfinite().all():
            raise RuntimeError("Invalid write outside mask or non-finite table")
        if host and not torch.equal(values.bfloat16(), state.table.weight[block]):
            raise RuntimeError("Stale host lookup")
        record["changed_rows"] += int(changed_rows.sum())
        record["changed_elements"] += int(changed.sum())
        record["changed_bytes"] += int(prev.ne(new).sum())
    tables.append(record)
    return mask


def measure_wait(state, barrier, tables):
    """Bracket all six SUMs on the compute stream; never time these as training."""
    marks, phases, refresh = [], [], []

    def mark():
        event = torch.npu.Event(enable_timing=True)
        event.record()
        marks.append(event)

    def probe(tensor, group):
        if tensor.numel() == 1:
            mark()
            if barrier:
                dist.barrier(group=group)
        mark()
        dist.all_reduce(tensor, group=group)
        mark()

    start_ns = time.perf_counter_ns()
    mask = state.update("fused_prepare_writeback", events=phases, refresh_times=refresh,
                        reduction_probe=probe)
    stop_ns = time.perf_counter_ns()
    if len(marks) != 13 or len(phases) != 6:
        raise RuntimeError("Unexpected collective or phase count")
    tables.append(dict(layer=state.table.layer_id, start_ns=start_ns, refresh_end_ns=stop_ns,
                       h2d_ms=phases[0].elapsed_time(phases[1]),
                       before_scalar_ms=phases[1].elapsed_time(marks[0]),
                       fence_ms=marks[0].elapsed_time(marks[1]),
                       sums_ms=[a.elapsed_time(b) for a, b in zip(marks[1::2], marks[2::2], strict=True)],
                       sum_start_ms=[phases[0].elapsed_time(a) for a in marks[1::2]],
                       d2h_ms=phases[4].elapsed_time(phases[5]), refresh_ms=refresh[0]))
    return mask


def run(args, device, vocab, train, mesh, case, step, barrier):
    model, states, opt = build_case(args, vocab, device, mesh, case)
    records = []
    for index, (ids, _) in enumerate(train, 1):
        tables = []

        def inspect(state):
            if args.mode == "wait":
                return measure_wait(state, barrier, tables)
            return check_writeback(state, case, step, tables)

        loss = train_step(model, states, opt, ids, CASES[case], None, table_update=inspect)[0]
        if not math.isfinite(loss) or [t["layer"] for t in tables] != [1, 4]:
            raise RuntimeError("Invalid PTB loss or table order")
        records.append(dict(step=index, loss=loss, ranks=gather(tables)))
        if not dist.get_rank():
            print(case, step, barrier, index, loss, flush=True)
    return dict(case=case, weight_step=step, barrier=barrier, rows_per_rank=len(states[0].weight),
                records=records)


def verify(report):
    if report["mode"] == "wait":
        natural, fenced = report["runs"]
        if [r["loss"] for r in natural["records"]] != [r["loss"] for r in fenced["records"]]:
            raise RuntimeError("Barrier changed the loss trajectory")
        return
    for offset in (0, 3):
        reference, *others = report["runs"][offset:offset+3]
        for i, record in enumerate(reference["records"]):
            for other in others:
                measured = other["records"][i]
                if measured["loss"] != record["loss"]:
                    raise RuntimeError("Different PTB input trajectory")
                for rank, expected in enumerate(record["ranks"]):
                    for j, table in enumerate(expected):
                        common = {k: v for k, v in table.items() if k != "before_fp8"}
                        if common != measured["ranks"][rank][j]:
                            raise RuntimeError(f"Mismatch: {other['case']} step {i+1}, rank {rank}, table {j}")
            if offset and any(not sum(rank[j]["changed_rows"] for rank in record["ranks"]) for j in (0, 1)):
                raise RuntimeError("Positive control did not move both tables")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("wait", "writeback"), required=True)
    p.add_argument("--steps", type=int, required=True)
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False)
    args = p.parse_args()
    if args.steps < 1 or args.output.exists():
        p.error("Use a new file and at least one step")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps)
        report = dict(mode=args.mode, steps=args.steps, ranks=dist.get_world_size(), cards=visible_devices(),
                      device=torch.npu.get_device_name(), torch=str(torch.__version__), torch_npu=torch_npu.__version__,
                      tilelang=tilelang.__version__, seed=args.seed, recipe=RECIPE, width=WIDTH,
                      targets_per_step=args.batch * args.length * dist.get_world_size(),
                      train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                      cpu_affinity=gather(sorted(os.sched_getaffinity(0))), runs=[], passed=False)

        def save():
            if not dist.get_rank():
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

        cases = ([("fused_ddr", WEIGHT_STEP, barrier) for barrier in (False, True)] if args.mode == "wait"
                 else [(case, step, False) for step in (WEIGHT_STEP, .00045) for case in CASES])
        for case, step, barrier in cases:
            gc.collect()
            torch.npu.empty_cache()
            report["runs"].append(run(args, device, vocab, train, mesh, case, step, barrier))
            save()
        verify(report)
        report["passed"] = True
        save()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
