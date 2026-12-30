"""Diagnostic only: event intervals of the device update, plus local graph replays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
import benchmark_sinkhorn_single as bench
import fsdp_ascendc
import fsdp_deepseek

BACKENDS = {"ds": fsdp_deepseek, "tr": bench.tr, "ac": fsdp_ascendc}
FIELDS = ["prepare", "threshold_sum", "screen"] + ["local", "column_sum", "rescale"] * 5 + ["write"]


def trace(initial, name, events, snapshot=None):
    # Instrument only this benchmark's copy of the common five-round loop.
    def balance(lengths, global_rows, group, update):
        total = lengths.sum()
        events[1].record()
        dist.all_reduce(total, group=group)
        events[2].record()
        keep = lengths > total / global_rows * 0.001
        rows, cols = keep.float(), lengths.new_ones(256)
        events[3].record()
        for i in range(5):
            if snapshot is not None:
                snapshot.append((update, rows.clone(), cols.clone()))
            sums = update(rows, cols)
            events[4 + i * 3].record()
            dist.all_reduce(sums, group=group)
            events[5 + i * 3].record()
            cols.div_(sums.sqrt().add_(1e-20)).masked_fill_(sums <= 0, 0)
            events[6 + i * 3].record()
        return rows, cols, keep

    w, m, g = initial
    w, m = w.clone().view(torch.float8_e4m3fn), m.clone()
    bench.select(name)
    with patch.object(BACKENDS[name], "_balance", balance):
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        events[0].record()
        keep = bench.sinkhorn_momentum(w, m, g, 0.0003, bench.GLOBAL, dist.group.WORLD)
        events[-1].record()
        events[-1].synchronize()
    return (w.view(torch.uint8), m, keep), [a.elapsed_time(b) for a, b in zip(events, events[1:])]


def capture(states, rounds):
    # Replay each round's actual input scalings, without Python launches or VP communication.
    stream = torch.npu.Stream()
    count = 20 // rounds
    rows = torch.stack([r for _, r, _ in states[:rounds]] * count)
    buffer = rows.clone()
    def run():
        results = []
        for i, row in enumerate(buffer.unbind()):
            update, _, c = states[i % rounds]
            results.append(update(row, c))
        return results

    torch.npu.synchronize()
    with torch.npu.stream(stream):
        expected = [x.clone() for x in run()]
        updated = buffer.clone()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = run()
    buffer.copy_(rows)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(buffer, updated) and torch.equal(torch.stack(actual), torch.stack(expected))
    return graph, buffer, rows, count, states, actual


def replay(snapshots, repeat, rounds):
    graphs = {k: capture(v, rounds) for k, v in snapshots.items()}
    samples = {k: [] for k in graphs}
    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    for i in range(-6, repeat):
        for name in bench.order(list(graphs), i):
            graph, buffer, rows, count, *_ = graphs[name]
            buffer.copy_(rows)
            torch.npu.synchronize()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            if i >= 0:
                samples[name].append(start.elapsed_time(end) / count)
    return samples


def measure(n, args):
    initial = bench.inputs(n, args.seed + dist.get_rank())
    events = [torch.npu.Event(enable_timing=True) for _ in range(len(FIELDS) + 1)]
    ref = bench.full(initial, "ds", 0.0003)
    snapshots = {k: [] for k in BACKENDS}
    samples = {k: [] for k in BACKENDS}
    for name in BACKENDS:
        actual, _ = trace(initial, name, events, snapshots[name])
        assert all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(actual, ref))
    for i in range(-6, args.repeat):
        for name in bench.order(list(BACKENDS), i):
            _, times = trace(initial, name, events)
            if i >= 0:
                samples[name].append(times)
    return dict(n=n, trace=samples, one=replay(snapshots, args.repeat, 1),
                five=replay(snapshots, args.repeat, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=bench.SIZES)
    parser.add_argument("--seed", type=int, default=2847)
    parser.add_argument("--repeat", type=int, default=24)
    args = parser.parse_args(sys.argv[2:])
    assert not args.output.exists()
    backend = bench.set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        assert dist.get_world_size() == 4
        bench.load_extension()
        cases = []
        for n in args.sizes:
            cases.append(measure(n, args))
            if not dist.get_rank():
                print("rows", n, "verified", flush=True)
        ranks = [None] * 4
        dist.all_gather_object(ranks, cases)
        if not dist.get_rank():
            report = dict(cards=visible_devices(), fields=FIELDS, seed=args.seed, repeat=args.repeat,
                          queue=os.getenv("TASK_QUEUE_ENABLE"), algo=os.getenv("HCCL_ALGO"),
                          source=hashlib.sha256(Path(bench.tr.__file__).read_bytes()).hexdigest(), ranks=ranks)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
