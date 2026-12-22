"""Profile one real PTB table update per trace; measure separately without the profiler."""
import argparse
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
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
from compare_sinkhorn_tilelang_training import train_step
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH, update_chunked
from validate_sinkhorn_ptb import batches, build, corpus, digest

MODES = ("baseline", "fused_prepare_writeback")
PHASES = ("01_prepare", "02_balance_x5", "03_writeback")


def profiler(directory):
    if dist.get_rank():
        return nullcontext()
    p = torch_npu.profiler
    directory.mkdir(parents=True, exist_ok=False)
    return p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        schedule=p.schedule(wait=0, warmup=0, active=1, repeat=1),
        profile_memory=True,
        on_trace_ready=p.tensorboard_trace_handler(str(directory), worker_name="rank0"),
        experimental_config=p._ExperimentalConfig(
            profiler_level=p.ProfilerLevel.Level1, aic_metrics=p.AiCMetrics.PipeUtilization,
            export_type=[p.ExportType.Db, p.ExportType.Text]),
    )


def stage(state):
    device = state.gradient.device
    weight = state.weight.to(device, non_blocking=True).view(torch.float8_e4m3fn)
    return weight, state.momentum.to(device, non_blocking=True)


def kernel(mode, weight, momentum, grad, boundary):
    if mode == "baseline":
        return update(weight, momentum, grad, RECIPE, phase_end=boundary)
    return update_chunked(weight, momentum, grad, 131_072, mode, phase_end=boundary)


def measure(state, mode):
    # Re-stage the same W/M each time; no copies or stage synchronizations in the timed region.
    weight, momentum = stage(state)
    events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
    marks = iter(events)
    dist.barrier()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    initial = torch.npu.memory_allocated()

    def mark():
        next(marks).record()

    mark()
    mask = kernel(mode, weight, momentum, state.gradient, mark)
    mark()
    torch.npu.synchronize()
    phases = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    return dict(ms=phases + [events[0].elapsed_time(events[-1])],
                initial=initial, peak=torch.npu.max_memory_allocated())


def trace_core(state, mode, directory):
    weight, momentum = stage(state)
    dist.barrier()
    torch.npu.synchronize()
    phases = iter(PHASES)
    with profiler(directory) as prof:
        with ExitStack() as stack:
            def begin_phase():
                # Align the visual markers with completed device work ONLY in this capture.
                torch.npu.synchronize()
                stack.close()
                if prof is not None:
                    stack.enter_context(torch.profiler.record_function("Engram/" + next(phases)))

            begin_phase()
            mask = kernel(mode, weight, momentum, state.gradient, begin_phase)
            torch.npu.synchronize()
        if prof is not None:
            prof.step()
    return [digest(t) for t in (weight, momentum, mask)]


def trace_layer(state, mode, directory):
    # The unmodified offload path, including the blocking mask copy and CPU refresh.
    dist.barrier()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    initial = torch.npu.memory_allocated()
    with profiler(directory) as prof:
        mask = state.update(mode, trace=prof is not None)
        torch.npu.synchronize()
        if prof is not None:
            prof.step()
    memory = dict(initial=initial, peak=torch.npu.max_memory_allocated(),
                  reserved_peak=torch.npu.max_memory_reserved(), end=torch.npu.memory_allocated())
    return mask, memory


def focus(state, output):
    result = dict(rank=dist.get_rank(), samples={k: [] for k in MODES}, layer={}, sha256={})
    for i in range(12):
        for mode in MODES if i % 2 == 0 else reversed(MODES):
            sample = measure(state, mode)
            if i >= 2:
                result["samples"][mode].append(sample)

    for mode in MODES:
        torch.npu.empty_cache()
        result["sha256"]["core/" + mode] = trace_core(state, mode, output / "core" / mode)

    # Restore the host inputs between runs. Both refreshes write the same values
    # to the same lookup rows (checked below); only the fused result advances training.
    old_w, old_m = state.weight.clone(), state.momentum.clone()
    for mode in MODES:
        torch.npu.empty_cache()
        mask, memory = trace_layer(state, mode, output / "layer" / mode)
        result["layer"][mode] = memory
        result["sha256"]["layer/" + mode] = [digest(t) for t in (state.weight, state.momentum, mask)]
        if mode == "baseline":
            del mask
            state.weight.copy_(old_w)
            state.momentum.copy_(old_m)
    if len(set(map(tuple, result["sha256"].values()))) != 1:
        raise RuntimeError(f"Different W, M or keep mask on rank {dist.get_rank()}: {result['sha256']}")
    result["kept"] = int(mask.cpu().sum())
    return mask, result


def sample_step(model, states, opt, ids, mode):
    """Keep whole-step device sampling out of the MindStudio traces and timed replays."""
    device = ids.device
    done = threading.Event()
    points, ranges, peaks = [], [], {}

    def read():
        free, total = torch.npu.mem_get_info(device)
        points.append([(time.perf_counter_ns() - start) // 1000, total - free,
                       torch.npu.memory_allocated(device), torch.npu.memory_reserved(device)])

    def poll():
        torch.npu.set_device(device)
        while not done.wait(.002):
            read()

    def update_table(state):
        begin = time.perf_counter_ns()
        mask = state.update(mode)
        ranges.append([state.table.layer_id, (begin - start) // 1000, (time.perf_counter_ns() - start) // 1000])
        return mask

    dist.barrier()
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    if dist.get_rank() == 0:
        read()
        worker = threading.Thread(target=poll)
        worker.start()
    try:
        loss = train_step(model, states, opt, ids, mode, None, table_update=update_table, memory_log=peaks)[0]
    finally:
        if dist.get_rank() == 0:
            done.set()
            worker.join()
            read()
    return dict(loss=loss, layers_us=ranges, max_across_ranks=peaks, points=points)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False)
    args = p.parse_args()
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        if dist.get_world_size() not in (2, 4):
            raise ValueError("Use two or four ranks for the 3,000,320-row shard")
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, steps=12)
        memory = {}
        for mode in MODES:
            torch.npu.empty_cache()
            model, states, opt = build(args, vocab, device, mesh)
            for ids, _ in train[:-2]:
                train_step(model, states, opt, ids, mode, None, table_update=lambda s: s.update(mode))
            memory[mode] = sample_step(model, states, opt, train[-2][0], mode)
            if dist.get_rank() == 0:
                args.output.mkdir(parents=True, exist_ok=True)
                step_data = dict(step=len(train) - 1, columns=["us", "device_used", "allocated", "reserved"],
                                 modes=memory)
                (args.output / "step_memory.json").write_text(json.dumps(step_data) + "\n")
                print("Whole-step memory:", mode, memory[mode]["loss"], flush=True)
            if mode == "baseline":
                del model, states, opt
                gc.collect()

        local = {}

        def capture(state):
            if state is not states[0]:
                return state.update(MODES[1])
            mask, record = focus(state, args.output)
            local.update(record)
            return mask

        loss = train_step(model, states, opt, train[-1][0], MODES[1], None, table_update=capture)[0]
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, local)
        if dist.get_rank() == 0:
            report = dict(step=len(train), layer=states[0].table.layer_id, loss_before_update=loss,
                          seed=args.seed, batch=args.batch, length=args.length, recipe=RECIPE,
                          weight_step=WEIGHT_STEP, rows_per_rank=states[0].table.local_rows, width=WIDTH,
                          cards=visible_devices(), device=torch.npu.get_device_name(), torch=str(torch.__version__),
                          torch_npu=torch_npu.__version__, tilelang=tilelang.__version__,
                          train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                          phases=[*PHASES, "total"], ranks=ranks)
            (args.output / "samples.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("Capture complete:", args.output, "loss:", loss, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
