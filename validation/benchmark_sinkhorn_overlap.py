"""Six-layer PTB: serial DDR vs one-slot transfer overlap, including pipeline drain.

Early update modes require a single backward with no accumulated gradients,
global clipping, loss scaling, step skipping or tied tables.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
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

from benchmark_sinkhorn_activity import refresh_lookup
from benchmark_sinkhorn_offload_training import update_shard
from compare_sinkhorn_placement import build_case, gather, signature
from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, update_chunked
from validate_sinkhorn_ptb import batches, corpus, digest

MODE = "fused_prepare_writeback"
CASES = ("serial", "within_step", "across_steps", "hbm")
SIDE_STREAM = ("side_stream", "side_background")
EARLY = ("backward", "background", *SIDE_STREAM)
BACKGROUND = ("post_grad", "background", "side_background")


def stamp(stream):
    return stream.record_event(torch.npu.Event(enable_timing=True))


class Pipeline:
    """Reuse each region of the same W/M slot only after its outgoing DMA."""

    def __init__(self, states, chunk_rows, case, group):
        self.early = case in EARLY
        self.first, self.last = reversed(states) if self.early else states
        self.training = torch.npu.current_stream()
        self.compute = torch.npu.Stream() if case in SIDE_STREAM else self.training
        self.group = group if case in SIDE_STREAM else None
        self.upload, self.download = torch.npu.Stream(), torch.npu.Stream()
        self.chunk_rows = chunk_rows
        self.defer = case != "within_step"
        self.split = self.early or case in ("weights_first", "post_grad")
        self.pending = None
        self.returning = None
        self.worker = None
        self.slot = [torch.empty_like(t, device=self.first.gradient.device)
                     for t in (self.first.weight, self.first.momentum)]
        self.masks = [torch.empty(len(s.weight), dtype=torch.bool, pin_memory=True) for s in states]
        if self.first.weight.shape != self.last.weight.shape:
            raise ValueError("Expected equal-sized table shards")
        self.hooks = [self.last.table.register_forward_pre_hook(self.before_lookup)]
        if case in BACKGROUND:
            self.worker = ThreadPoolExecutor(max_workers=1, initializer=torch.npu.set_device,
                                             initargs=(self.first.gradient.device,))
            self.refreshes = {}
            self.hooks.append(self.first.table.register_forward_pre_hook(self.before_lookup))
        if self.early:
            # Pinned TorchHostFetch supplies a per-table leaf only after owner reduction.
            for state in states:
                self.hooks.append(state.table._grad_keepalive.register_post_accumulate_grad_hook(
                    lambda _, state=state: self.on_gradient(state)))

    def before_lookup(self, module, inputs):
        if self.worker:
            self.join_refresh(module)
        else:
            self.refresh_last()

    def schedule_refresh(self, index, state, ready):
        if state.table in self.refreshes:
            raise RuntimeError("Unconsumed lookup refresh")

        def refresh():
            ready.synchronize()
            start = time.perf_counter_ns()
            rows = refresh_lookup(state.weight, self.masks[index], state.table.weight.data)
            return (time.perf_counter_ns() - start) / 1e6, rows

        self.refreshes[state.table] = self.worker.submit(refresh), self.record

    def join_refresh(self, table):
        if table in self.refreshes:
            task, record = self.refreshes.pop(table)
            start = time.perf_counter_ns()
            elapsed, rows = task.result()
            record[f"layer{table.layer_id}_join_ms"] = (time.perf_counter_ns() - start) / 1e6
            record[f"layer{table.layer_id}_refresh_ms"] = elapsed
            record[f"layer{table.layer_id}_rows"] = rows

    def refresh_last(self):
        if self.pending is None:
            return
        done, record = self.pending
        start = time.perf_counter_ns()
        done.synchronize()
        record["tail_wait_ms"] = (time.perf_counter_ns() - start) / 1e6
        refresh_lookup(self.last.weight, self.masks[1], self.last.table.weight.data)
        self.pending = None

    def finish_return(self):
        if self.returning is None:
            return
        start = time.perf_counter_ns()
        self.out_end.synchronize()
        if self.split:
            self.returning["momentum_wait_ms"] = (time.perf_counter_ns() - start) / 1e6
            self.returning["tail_weight_ms"] = self.out_start.elapsed_time(self.weight_ready)
        self.returning["tail_d2h_ms"] = self.out_start.elapsed_time(self.out_end)
        self.returning = None

    def drain(self):
        if self.worker:
            self.join_refresh(self.first.table)
            self.join_refresh(self.last.table)
        self.refresh_last()
        self.finish_return()

    def close(self):
        for hook in self.hooks:
            hook.remove()
        if self.worker:
            self.worker.shutdown()

    def prefetch(self, step, record):
        if self.pending is not None or (self.worker and self.refreshes):
            raise RuntimeError("Previous table still owns the slot")
        self.finish_return()
        self.step, self.record = step, record
        self.issued = []
        with torch.npu.stream(self.upload):
            self.start = stamp(self.upload)
            for dst, src in zip(self.slot, (self.first.weight, self.first.momentum), strict=True):
                dst.copy_(src, non_blocking=True)
            self.ready = stamp(self.upload)
            self.upload_end = self.ready

    def update(self, state, step):
        w, m = self.slot
        if state is self.first:
            self.before_wait = stamp(self.compute)
        self.compute.wait_event(self.ready)
        if state is self.first:
            self.after_wait = stamp(self.compute)
        elif self.early:
            self.after_second = stamp(self.compute)
        return update_chunked(w.view(torch.float8_e4m3fn), m, state.gradient, 131072, MODE,
                              weight_step=step, group=self.group)

    def exchange(self, mask):
        self.download.wait_stream(self.compute)
        self.parts = []
        with torch.npu.stream(self.download):
            self.masks[0].copy_(mask, non_blocking=True)
        for device, outgoing, incoming in zip(self.slot, (self.first.weight, self.first.momentum),
                                               (self.last.weight, self.last.momentum), strict=True):
            for offset in range(0, len(device), self.chunk_rows):
                block = slice(offset, offset + self.chunk_rows)
                with torch.npu.stream(self.download):
                    read = stamp(self.download)
                    outgoing[block].copy_(device[block], non_blocking=True)
                    free = stamp(self.download)
                with torch.npu.stream(self.upload):
                    self.upload.wait_event(free)
                    write = stamp(self.upload)
                    device[block].copy_(incoming[block], non_blocking=True)
                    self.ready = stamp(self.upload)
                self.parts.append((read, free, write, self.ready))
            if self.worker and outgoing is self.first.weight:
                self.schedule_refresh(0, self.first, free)

    def return_last(self, mask):
        self.download.wait_stream(self.compute)
        with torch.npu.stream(self.download):
            self.out_start = stamp(self.download)
            self.masks[1].copy_(mask, non_blocking=True)
            self.last.weight.copy_(self.slot[0], non_blocking=True)
            self.weight_ready = stamp(self.download) if self.split else None
            self.last.momentum.copy_(self.slot[1], non_blocking=True)
            self.out_end = stamp(self.download)
        if self.worker:
            self.schedule_refresh(1, self.last, self.weight_ready)
        else:
            self.pending = (self.weight_ready if self.split else self.out_end), self.record
        self.returning = self.record

    @torch.no_grad()
    def on_gradient(self, state):
        if len(self.issued) >= 2 or state is not (self.first, self.last)[len(self.issued)]:
            raise RuntimeError("Expected exactly one owner gradient per table, layer 4 then layer 1")
        state.collect_gradient()
        if self.compute != self.training:
            self.compute.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.compute):
            if self.issued:
                self.before_second = stamp(self.compute)
            mask = self.update(state, self.step)
            self.issued.append(mask)
            if state is self.first:
                self.exchange(mask)
            else:
                self.return_last(mask)

    def submit(self):
        if self.early:
            if len(self.issued) != 2:
                raise RuntimeError("Missing backward hook")
            masks = self.issued[::-1]
        else:
            first = self.update(self.first, self.step)
            self.exchange(first)
            last = self.update(self.last, self.step)
            self.return_last(last)
            masks = [first, last]
        if not self.worker:
            self.parts[-1][1].synchronize()
            refresh_lookup(self.first.weight, self.masks[0], self.first.table.weight.data)
        if self.early:
            self.after_second.synchronize()
            self.record["second_wait_ms"] = self.before_second.elapsed_time(self.after_second)
        if not self.defer:
            self.drain()
        return masks

    def timings(self, record):
        record["head_h2d_ms"] = self.start.elapsed_time(self.upload_end)
        record["head_wait_ms"] = self.before_wait.elapsed_time(self.after_wait)
        record["swap_d2h_ms"] = sum(a.elapsed_time(b) for a, b, _, _ in self.parts)
        record["swap_h2d_ms"] = sum(a.elapsed_time(b) for _, _, a, b in self.parts)
        record["swap_span_ms"] = self.parts[0][0].elapsed_time(self.ready)
        record["swap_overlap_ms"] = record["swap_d2h_ms"] + record["swap_h2d_ms"] - record["swap_span_ms"]


def run_case(args, case, train, model, states, opt, group):
    pipe = None if case in ("serial", "hbm") else Pipeline(states, args.chunk_rows, case, group)
    try:
        return measure(args, case, train, model, states, opt, pipe)
    finally:
        if pipe:
            pipe.close()


def measure(args, case, train, model, states, opt, pipe):
    compute = torch.npu.current_stream()
    records = []
    losses = []
    initial = [s.weight.detach().cpu().clone() for s in states] if args.live else None
    for index, (ids, _) in enumerate(train):
        # Two continuous windows, each starting and ending with no work in flight.
        if index in (0, args.warmup):
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            window_start = time.perf_counter_ns()
        started = time.perf_counter_ns()
        record = dict(step=index + 1)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        if pipe:
            pipe.prefetch(args.weight_step, record)
        loss.backward()
        if not pipe or not pipe.early:
            for state in states:
                state.collect_gradient()
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad.div_(dist.get_world_size())
        compute.synchronize()
        gradients = time.perf_counter_ns()
        with torch.no_grad():
            if pipe:
                masks = pipe.submit()
            elif case == "hbm":
                masks = [update_shard(s, MODE, weight_step=args.weight_step) for s in states]
            else:
                events = [[], []]
                masks = [s.update(MODE, events=e, weight_step=args.weight_step)
                         for s, e in zip(states, events, strict=True)]
            opt.step()
        compute.synchronize()
        if pipe and index + 1 in (args.warmup, len(train)):
            pipe.drain()
        stop = time.perf_counter_ns()
        record.update(step_ms=(stop - started) / 1e6, after_grad_ms=(stop - gradients) / 1e6)
        if pipe:
            pipe.timings(record)
        elif case == "serial":
            record["head_h2d_ms"] = events[0][0].elapsed_time(events[0][1])
            record["swap_d2h_ms"] = events[0][-2].elapsed_time(events[0][-1])
            record["swap_h2d_ms"] = events[1][0].elapsed_time(events[1][1])
            record["swap_span_ms"] = events[0][-2].elapsed_time(events[1][1])
            record["tail_d2h_ms"] = events[1][-2].elapsed_time(events[1][-1])
        records.append(record)
        losses.append(loss.detach())
        del loss
    elapsed = (stop - window_start) / 1e6
    allocated, reserved = torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved()
    values = torch.stack(losses).float()
    dist.all_reduce(values)
    losses = values.div_(dist.get_world_size()).tolist()
    if not all(map(math.isfinite, losses)):
        raise RuntimeError("Nonfinite loss")
    changed = []
    for i, state in enumerate(states):
        count = 0
        for at in range(0, len(state.weight), 65536):
            sl = slice(at, at + 65536)
            actual = state.weight[sl].cpu().view(torch.float8_e4m3fn).float()
            if case != "hbm" and not torch.equal(actual.bfloat16(), state.table.weight[sl]):
                raise RuntimeError("Stale BF16 lookup after drain")
            if initial is not None:
                count += int(actual.ne(initial[i][sl].view(torch.float8_e4m3fn).float()).sum())
        if initial is not None:
            changed.append(count)
    lookup = None if case == "hbm" else [digest(s.table.weight) for s in states]
    ranks = gather(dict(records=records, elapsed_ms=elapsed, allocated=allocated, reserved=reserved,
                        changed=changed, lookup=lookup, cpus=sorted(os.sched_getaffinity(0))))
    return dict(case=case, losses=losses, ranks=ranks, final=signature(model, states, masks))


def summarize(run, warmup):
    ranks = run["ranks"]
    steps = [r["records"][warmup:] for r in ranks]
    result = dict(mean_ms=max(r["elapsed_ms"] for r in ranks) / len(steps[0]),
                  allocated_gb=max(r["allocated"] for r in ranks) / 1e9,
                  reserved_gb=max(r["reserved"] for r in ranks) / 1e9)
    for key in steps[0][0]:
        if key.endswith("_ms"):
            values = sorted(max(r[key] for r in step) for step in zip(*steps, strict=True))
            result[key] = [statistics.median(values), values[math.ceil(len(values) * .95) - 1]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=36)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--chunk-rows", type=int, default=131072)
    p.add_argument("--live", action="store_true", help="Amplify updates for a separate numerical control")
    p.add_argument("--cases", nargs="+", choices=(*CASES, "weights_first", "post_grad", *EARLY), default=CASES)
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False)
    args = p.parse_args()
    if not 0 < args.warmup < args.steps or args.chunk_rows <= 0 or args.output.exists():
        p.error("Use a fresh output, positive chunk size, warmup and measured steps")
    if "serial" not in args.cases or len(set(args.cases)) != len(args.cases):
        p.error("Include the serial control and use each case once")
    args.weight_step = .00045 if args.live else WEIGHT_STEP
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        group = dist.new_group(backend="hccl") if any(c in SIDE_STREAM for c in args.cases) else None
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(steps=args.steps, warmup=args.warmup, seed=args.seed, depth=6, layers=[1, 4],
                      chunk_rows=args.chunk_rows, weight_step=args.weight_step, recipe=RECIPE,
                      ranks=dist.get_world_size(), cards=visible_devices(), device=torch.npu.get_device_name(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, tilelang=tilelang.__version__,
                      train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                      targets_per_step=args.batch * args.length * dist.get_world_size(), runs=[], passed=False)
        for case in args.cases:
            gc.collect()
            torch.npu.empty_cache()
            if not dist.get_rank():
                print(case, flush=True)
            storage = "fused_hbm" if case == "hbm" else "fused_ddr"
            model, states, opt = build_case(args, vocab, device, mesh, storage)
            report["local_rows"] = len(states[0].weight)
            run = run_case(args, case, train, model, states, opt, group)
            del model, states, opt
            report["runs"].append(run)
            run["summary"] = summarize(run, args.warmup)
            if not dist.get_rank():
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(run["summary"], flush=True)
        serial = next(r for r in report["runs"] if r["case"] == "serial")
        for run in report["runs"]:
            if run["losses"] != serial["losses"] or run["final"] != serial["final"]:
                raise RuntimeError(f"Different loss or final state: {run['case']}")
            for a, b in zip(run["ranks"], serial["ranks"], strict=True):
                if a["lookup"] is not None and a["lookup"] != b["lookup"]:
                    raise RuntimeError("Lookup mismatch")
                if a["changed"] != b["changed"] or (args.live and not all(a["changed"])):
                    raise RuntimeError("Failed positive control")
        report["passed"] = True
        if not dist.get_rank():
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
