"""Compare three schemes in the same six-layer PTB loop. C uses across_steps only."""
import argparse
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

from compare_sinkhorn_placement import build_case, gather, signature
from sinkhorn_update import FUSED_SCHEDULE, RECIPE, WEIGHT_STEP, update, refresh_lookup
from validate_sinkhorn_ptb import batches, corpus, digest

CASES = (("official_hbm", "official"), ("fused_hbm", "tilelang"), ("fused_hbm", "ascendc"),
         ("fused_ddr", "tilelang"), ("fused_ddr", "ascendc"))


def stamp(stream):
    return stream.record_event(torch.npu.Event(enable_timing=True))


class Pipeline:
    """Reuse each region of the same W/M slot only after its outgoing DMA."""

    def __init__(self, states, chunk_rows, backend):
        self.backend = backend
        self.first, self.last = states
        self.compute = torch.npu.current_stream()
        self.upload, self.download = torch.npu.Stream(), torch.npu.Stream()
        self.chunk_rows = chunk_rows
        self.pending = self.returning = None
        self.slot = [torch.empty_like(t, device=self.first.gradient.device)
                     for t in (self.first.weight, self.first.momentum)]
        self.masks = [torch.empty(len(s.weight), dtype=torch.bool, pin_memory=True) for s in states]
        if self.first.weight.shape != self.last.weight.shape:
            raise ValueError("Expected equal-sized table shards")
        self.hook = self.last.table.register_forward_pre_hook(self.before_lookup)

    def before_lookup(self, module, inputs):
        self.refresh_last()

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
        self.out_end.synchronize()
        self.returning["tail_d2h_ms"] = self.out_start.elapsed_time(self.out_end)
        self.returning = None

    def drain(self):
        self.refresh_last()
        self.finish_return()

    def close(self):
        self.hook.remove()

    def prefetch(self, step, record):
        if self.pending is not None:
            raise RuntimeError("Previous table still owns the slot")
        self.finish_return()
        self.step, self.record = step, record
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
        return update(w.view(torch.float8_e4m3fn), m, state.gradient, backend=self.backend, weight_step=step)

    def load_block(self, device, incoming, block):
        device[block].copy_(incoming[block], non_blocking=True)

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
                    self.load_block(device, incoming, block)
                    self.ready = stamp(self.upload)
                self.parts.append((read, free, write, self.ready))

    def return_last(self, mask):
        self.download.wait_stream(self.compute)
        with torch.npu.stream(self.download):
            self.out_start = stamp(self.download)
            self.masks[1].copy_(mask, non_blocking=True)
            self.last.weight.copy_(self.slot[0], non_blocking=True)
            self.last.momentum.copy_(self.slot[1], non_blocking=True)
            self.out_end = stamp(self.download)
        self.pending = self.out_end, self.record
        self.returning = self.record

    def submit(self):
        first = self.update(self.first, self.step)
        self.exchange(first)
        last = self.update(self.last, self.step)
        self.return_last(last)
        self.parts[-1][1].synchronize()
        refresh_lookup(self.first.weight, self.masks[0], self.first.table.weight.data)
        return [first, last]

    def timings(self, record):
        record["head_h2d_ms"] = self.start.elapsed_time(self.upload_end)
        record["head_wait_ms"] = self.before_wait.elapsed_time(self.after_wait)
        record["swap_d2h_ms"] = sum(a.elapsed_time(b) for a, b, _, _ in self.parts)
        record["swap_h2d_ms"] = sum(a.elapsed_time(b) for _, _, a, b in self.parts)
        record["swap_span_ms"] = self.parts[0][0].elapsed_time(self.ready)
        record["swap_overlap_ms"] = record["swap_d2h_ms"] + record["swap_h2d_ms"] - record["swap_span_ms"]


def run_case(args, case, backend, train, model, states, opt):
    pipe = Pipeline(states, args.chunk_rows, backend) if case == "fused_ddr" else None
    try:
        return measure(args, case, backend, train, model, states, opt, pipe)
    finally:
        if pipe:
            pipe.drain()
            pipe.close()


def measure(args, case, backend, train, model, states, opt, pipe):
    compute = torch.npu.current_stream()
    records = []
    losses = []
    initial = [s.weight.detach().cpu().clone() for s in states] if args.live or args.check_changes else None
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
            else:
                masks = [update(s.weight.view(torch.float8_e4m3fn), s.momentum, s.gradient,
                                backend=backend, weight_step=args.weight_step) for s in states]
            opt.step()
        compute.synchronize()
        if pipe and index + 1 in (args.warmup, len(train)):
            pipe.drain()
        stop = time.perf_counter_ns()
        record.update(step_ms=(stop - started) / 1e6, after_grad_ms=(stop - gradients) / 1e6)
        if pipe:
            pipe.timings(record)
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
            if pipe is not None and not torch.equal(actual.bfloat16(), state.table.weight[sl]):
                raise RuntimeError("Stale BF16 lookup after drain")
            if initial is not None:
                count += int(actual.ne(initial[i][sl].view(torch.float8_e4m3fn).float()).sum())
        if initial is not None:
            changed.append(count)
    lookup = None if pipe is None else [digest(s.table.weight) for s in states]
    ranks = gather(dict(records=records, elapsed_ms=elapsed, allocated=allocated, reserved=reserved,
                        changed=changed, lookup=lookup, cpus=sorted(os.sched_getaffinity(0))))
    return dict(case=case, backend=backend, losses=losses, ranks=ranks, final=signature(model, states, masks))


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
    p.add_argument("--check-changes", action="store_true", help="Count FP8 moves against initial W after drain")
    p.add_argument("--ascendc-only", action="store_true", help="Run B and C without importing any TileLang kernel")
    p.add_argument("--reverse", action="store_true")
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False)
    args = p.parse_args()
    if not 0 < args.warmup < args.steps or args.chunk_rows <= 0 or args.output.exists():
        p.error("Use a fresh output, positive chunk size, warmup and measured steps")
    cases = [c for c in CASES if not args.ascendc_only or c[1] == "ascendc"]
    tl_version = None
    if not args.ascendc_only:
        import tilelang
        tl_version = tilelang.__version__
    args.weight_step = .00045 if args.live else WEIGHT_STEP
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        # Initialize the communicator before model construction, outside all timed windows.
        dist.barrier()
        torch.npu.synchronize()
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(**FUSED_SCHEDULE,
                      steps=args.steps, warmup=args.warmup, seed=args.seed, depth=6, layers=[1, 4],
                      chunk_rows=args.chunk_rows, weight_step=args.weight_step, recipe=RECIPE,
                      ranks=dist.get_world_size(), cards=visible_devices(), device=torch.npu.get_device_name(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, tilelang=tl_version,
                      train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                      targets_per_step=args.batch * args.length * dist.get_world_size(), runs=[], passed=False)
        for case, backend in (reversed(cases) if args.reverse else cases):
            gc.collect()
            torch.npu.empty_cache()
            if not dist.get_rank():
                print(case, backend, flush=True)
            model, states, opt = build_case(args, vocab, device, mesh, case)
            report["local_rows"] = len(states[0].weight)
            run = run_case(args, case, backend, train, model, states, opt)
            del model, states, opt
            report["runs"].append(run)
            run["summary"] = summarize(run, args.warmup)
            if not dist.get_rank():
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(run["summary"], flush=True)
        reference = report["runs"][0]
        lookups = []
        for run in report["runs"]:
            if run["losses"] != reference["losses"] or run["final"] != reference["final"]:
                raise RuntimeError(f"Different loss or final state: {run['case']}/{run['backend']}")
            if run["case"] == "fused_ddr":
                lookups.append([r["lookup"] for r in run["ranks"]])
            for a, b in zip(run["ranks"], reference["ranks"], strict=True):
                if a["changed"] != b["changed"]:
                    raise RuntimeError("FP8 change counts differ")
        if any(l != lookups[0] for l in lookups) or (args.live and not all(
                sum(rank["changed"][i] for rank in reference["ranks"]) > 0 for i in range(2))):
            raise RuntimeError("Lookup mismatch or failed positive control")
        report["tilelang_imported"] = "tilelang" in sys.modules
        if args.ascendc_only and report["tilelang_imported"]:
            raise RuntimeError("Unexpected TileLang import in native-only run")
        report["passed"] = True
        if not dist.get_rank():
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
