"""Measure serial host-table staging inside continuous DeepSeek-V4.1 training on Ascend."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import statistics
import sys

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

import torch
import torch.distributed as dist
import torch_npu
from benchmark_sinkhorn_tilelang import update
from compare_sinkhorn_tilelang_training import batch, build_trajectory, compare, evaluate, train_step
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH, update_chunked

PHASES = ("h2d", "prepare", "iterations", "writeback", "d2h")
CASES = (("hbm", "baseline"), ("hbm", "fused_prepare_writeback"), ("ddr", "baseline"),
         ("ddr", "fused_prepare_writeback"), ("ddr", "fused_prepare_writeback"), ("ddr", "baseline"))


def update_shard(table, kernel, events=None, trace=False, *, weight_step=WEIGHT_STEP, reduction_probe=None):
    """W and M on the host are authoritative across steps. G is produced on device."""
    device = table.gradient.device
    on_host = table.weight.device.type == "cpu"

    def label(name):
        return torch.profiler.record_function(name) if trace else nullcontext()

    def mark():
        if events is not None:
            event = torch.npu.Event(enable_timing=True)
            event.record()
            events.append(event)

    mark()
    master = table.master if kernel == "fp32_master" else None
    with label("Engram/stage_W_M_H2D"):
        # The master path regenerates the entire FP8 output from the FP32 master.
        weight = (torch.empty_like(table.weight, device=device) if master is not None
                  else table.weight.to(device, non_blocking=True))
        momentum = table.momentum.to(device, non_blocking=True)
    mark()
    tensors = (weight.view(torch.float8_e4m3fn), momentum, table.gradient)
    callback = mark if events is not None else None
    with label("Engram/SinkhornMomentum"):
        if kernel == "baseline":
            keep = update(*tensors, RECIPE, phase_end=callback, weight_step=weight_step)
        elif master is not None:
            keep = update_chunked(*tensors, 131_072, "fused_prepare_writeback",
                                  phase_end=callback, host_master=master, weight_step=weight_step)
        else:
            keep = update_chunked(*tensors, 131_072, kernel, phase_end=callback,
                                  weight_step=weight_step, reduction_probe=reduction_probe)
    mark()
    if on_host:
        with label("Engram/commit_W_M_D2H"):
            table.weight.copy_(weight, non_blocking=True)
            table.momentum.copy_(momentum, non_blocking=True)
    mark()
    # train_step synchronizes before the next host lookup or state inspection.
    return keep


def profile_context(directory, name, *, pipe=False):
    if directory is None or dist.get_rank() != 0:
        return nullcontext()
    directory.mkdir(parents=True, exist_ok=True)
    profiler = torch_npu.profiler
    config = None
    if pipe:
        config = profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
            export_type=[profiler.ExportType.Db, profiler.ExportType.Text],
        )
    return profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory / name)),
        experimental_config=config,
    )


def measure_phases(model, tables, opt, ids, kernel, device):
    rows = []
    for _ in range(6):
        events = []
        train_step(model, tables, opt, ids, kernel, None,
                   table_update=lambda t: update_shard(t, kernel, events))
        rows.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
    times = torch.tensor(rows[1:], device=device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return dict(zip(PHASES, times.T.tolist(), strict=True))


def run(args, device):
    rank, ranks = dist.get_rank(), dist.get_world_size()
    train_rng = torch.Generator().manual_seed(8451 + rank)
    eval_rng = torch.Generator().manual_seed(195 + rank)
    batches = [batch(train_rng, args.sequence_length).to(device) for _ in range(args.steps)]
    val = [batch(eval_rng, args.sequence_length).to(device) for _ in range(4)]
    predicted_tokens = ranks * batches[0].size(0) * (args.sequence_length - 1)
    cpu_affinity = [None] * ranks
    dist.all_gather_object(cpu_affinity, sorted(os.sched_getaffinity(0)))
    result = dict(ranks=ranks, rows_per_rank=args.rows, width=WIDTH, seed=args.seed, recipe=RECIPE,
                  torch=str(torch.__version__), torch_npu=torch_npu.__version__, device=torch.npu.get_device_name(),
                  cards=visible_devices(), cpu_affinity=cpu_affinity,
                  steps=args.steps, warmup=args.warmup, predicted_tokens_per_step=predicted_tokens,
                  update_bytes_per_direction_ddr=args.rows * WIDTH * 5, runs=[])
    references = []
    expected = []
    for index, (placement, kernel) in enumerate(CASES):
        torch.npu.empty_cache()
        if rank == 0:
            print(f"Training {index + 1}/{len(CASES)} {placement} {kernel}", flush=True)
        model, tables, optimizer = build_trajectory(args, device, host_state=placement == "ddr")
        if placement == "ddr":
            assert tables[0].weight.is_pinned() and tables[0].momentum.is_pinned()
        def step_with_table(ids, mem=None, trace=False):
            return train_step(model, tables, optimizer, ids, kernel, None,
                              table_update=lambda t: update_shard(t, kernel, trace=trace), memory_log=mem)
        records = []
        run_data = dict(placement=placement, kernel=kernel, records=records)
        result["runs"].append(run_data)
        for i, ids in enumerate(batches):
            mem = {}
            loss, upd, wall, extra, keep = step_with_table(ids, mem)
            snap = tables[0].snapshot(keep[0])
            del keep
            errors = compare(snap, None if index == 0 else references[i], device)
            val_loss = evaluate(model, val) if (i + 1) % 8 == 0 or i + 1 == args.steps else None
            if index == 0:
                references.append(snap)
                expected.append((loss, val_loss))
            if (not math.isfinite(loss) or (val_loss is not None and not math.isfinite(val_loss))
                    or (loss, val_loss) != expected[i] or errors["weight_diff_bytes"]
                    or errors["momentum_max_abs"] or errors["mask_diff_rows"] or errors["unexpected_kept_rows"]):
                raise RuntimeError(f"Training differs at step {i + 1}: {loss}, {val_loss}, {errors}")
            records.append(dict(step=i + 1, loss=loss, val_loss=val_loss, update_ms=upd, step_ms=wall,
                                extra_bytes=extra, **mem, **errors))
        timed = records[args.warmup:]
        for key in ("step_ms", "update_ms"):
            times = sorted(x[key] for x in timed)
            run_data[key] = [statistics.median(times), times[math.ceil(0.95 * len(times)) - 1]]
        run_data["predicted_tokens_per_s"] = predicted_tokens * len(timed) * 1000 / sum(x["step_ms"] for x in timed)
        if index < 4:
            run_data["phase_samples_ms"] = measure_phases(model, tables, optimizer, batches[-1], kernel, device)
        if rank == 0:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(run_data["step_ms"], run_data["update_ms"], flush=True)
        if args.trace_dir and index in (2, 3):
            with profile_context(args.trace_dir, kernel):
                step_with_table(batches[-1], trace=True)
            dist.barrier()
        del model, optimizer, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1541)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.layers, args.engram_layers, args.dim, args.sequence_length = 2, (1,), 32, 16
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        if not (0 <= args.warmup < args.steps and 2048 % dist.get_world_size() == 0
                and args.rows >= 2048 // dist.get_world_size()):
            parser.error("invalid shard size, world size or measurement length")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
