"""Compare fixed-total VP4 partitions on identical data, outside the training loop."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
from fsdp_turbo.ops.sinkhorn_momentum import _balance as balance
from fsdp_turbo.utils.device import set_accelerator_compatible
import benchmark_sinkhorn_single as bench


def partitions():
    # Use the first marked step; take the same four VP8 shards as the earlier proxy.
    path = Path(__file__).with_name("review-20261231-vp8") / "ds_operator.json"
    ranks = json.loads(path.read_text())["ranks"]
    original = [ranks[i]["rows"][11][0] for i in (0, 2, 4, 7)]
    mean, remainder = divmod(sum(original), 4)
    even = [mean + int(i < remainder) for i in range(4)]
    stress = [mean // 2, mean, mean, sum(original) - 2 * mean - mean // 2]
    return dict(observed=original, even=even, rotate=original[2:] + original[:2], stress=stress)


def trace(initial, name, events):
    bench.select(name)
    weight, moment, grad = initial
    weight, moment = weight.clone().view(torch.float8_e4m3fn), moment.clone()
    reduce = balance._sum
    clock = iter(events)

    def marked(value, group):
        next(clock).record()
        result = reduce(value, group)
        next(clock).record()
        return result

    with patch.object(balance, "_sum", marked):
        torch.accelerator.synchronize()
        dist.barrier()
        torch.accelerator.synchronize()
        start = perf_counter_ns()
        next(clock).record()
        bench.sinkhorn_momentum(weight, moment, grad, 0.0003, bench.GLOBAL, dist.group.WORLD)
        next(clock).record()
        events[-1].synchronize()
        wall = (perf_counter_ns() - start) / 1.e6
    assert next(clock, None) is None
    return [wall, *[a.elapsed_time(b) for a, b in zip(events, events[1:])]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[2:])
    assert not args.output.exists()
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        assert dist.get_world_size() == 4
        rank = dist.get_rank()
        layouts = partitions()
        names = ["ds", "tr"]
        warmup, repeat = 8, 40
        initial = bench.inputs(sum(layouts["even"]), 2847)
        shards, checks = {}, {}
        for label, counts in layouts.items():
            start = sum(counts[:rank])
            shards[label] = tuple(t[start:start + counts[rank]] for t in initial)
            checks[label] = bench.check(shards[label], names, 0.0003)
        events = [torch.accelerator.Event(enable_timing=True) for _ in range(14)]
        records = {}
        for mode in ("plain", "trace"):
            results = {case: {n: [] for n in names} for case in layouts}
            for i in range(-warmup, repeat):
                for case in bench.order(list(layouts), i):
                    for name in bench.order(names, i):
                        if mode == "plain":
                            sample = bench.full(shards[case], name, 0.0003, events[:2])
                        else:
                            sample = trace(shards[case], name, events)
                        if i >= 0:
                            results[case][name].append(sample)
            records[mode] = results
        ranks = [None] * 4
        dist.all_gather_object(ranks, dict(checks=checks, records=records, cpus=sorted(os.sched_getaffinity(0))))
        if not rank:
            report = dict(cards=visible_devices(), layouts=layouts, warmup=warmup, repeat=repeat,
                          ranks=ranks, seed=2847, algo=os.getenv("HCCL_ALGO"), queue=os.getenv("TASK_QUEUE_ENABLE"))
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
