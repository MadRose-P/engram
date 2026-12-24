"""PTB model assembly and the historical synchronous placement experiment.

The current paired measurement is benchmark_sinkhorn_overlap.py, which imports
only the common resident table, model assembly, gather and state signature.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import threading

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

import torch
import torch.distributed as dist
import torch_npu

from sinkhorn_update import RECIPE, WEIGHT_STEP, WIDTH
from validate_sinkhorn_ptb import batches, build, corpus, digest

CASES = {"official_hbm": "baseline", "fused_hbm": "fused_prepare_writeback",
         "fused_ddr": "fused_prepare_writeback"}


class ResidentTable(torch.nn.Module):
    """Same owner routing as TorchHostOffloadEngram, reading FP8 rows directly in HBM."""

    def __init__(self, state):
        super().__init__()
        table = state.table
        if table.slots_per_hash != 1:
            raise ValueError("Only one slot per hash is supported")
        self.layer_id = table.layer_id
        self.local_rows = table.local_rows
        self.row_start = table.row_start
        self.register_buffer("gradient", state.gradient, persistent=False)
        self.register_buffer("weight", state.weight.to(self.gradient.device))
        self.register_buffer("momentum", state.momentum.to(self.gradient.device))

    def forward(self, ids):
        # Group requests by owner, then send each row only once per requester.
        unique, inverse = torch.unique(ids.flatten(), return_inverse=True)
        owners = torch.div(unique, self.local_rows, rounding_mode="floor")
        order = torch.argsort(owners)
        send = torch.bincount(owners, minlength=dist.get_world_size())
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        sizes = torch.cat([send, recv]).cpu().tolist()
        ranks = dist.get_world_size()
        self.send, self.recv = sizes[:ranks], sizes[ranks:]
        received = ids.new_empty((sum(self.recv),))
        dist.all_to_all_single(received, unique[order], self.recv, self.send)
        self.indices = (received - self.row_start).long()
        raw = self.weight.index_select(0, self.indices)
        values = raw.view(torch.float8_e4m3fn).float().to(torch.bfloat16)
        routed = values.new_empty((unique.numel(), WIDTH))
        dist.all_to_all_single(routed, values, self.send, self.recv)
        self.inverse, self.order = inverse, order
        self.lookup = routed[torch.argsort(order)][inverse].detach().requires_grad_()
        return self.lookup.view(*ids.shape, WIDTH)

    @torch.no_grad()
    def collect_gradient(self):
        # As in the host path, fold repeats locally in BF16, then sum per owner in FP32.
        local = self.lookup.new_zeros((self.order.numel(), WIDTH))
        local.index_add_(0, self.inverse, self.lookup.grad)
        received = local.new_empty((sum(self.recv), WIDTH))
        dist.all_to_all_single(received, local[self.order], self.recv, self.send)
        rows, inverse = torch.unique(self.indices, return_inverse=True)
        summed = torch.zeros((rows.numel(), WIDTH), dtype=torch.float32, device=rows.device)
        summed.index_add_(0, inverse, received.float())
        self.gradient.zero_()
        self.gradient.index_copy_(0, rows, summed.div_(dist.get_world_size()).to(torch.bfloat16))
        del self.lookup, self.indices, self.order, self.inverse


def gather(value):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value)
    return result


def signature(model, states, masks):
    params = hashlib.sha256()
    for name, p in model.named_parameters():
        if not getattr(p, "_engram_host_offload", False):
            params.update(name.encode())
            params.update(bytes.fromhex(digest(p)))
    return gather(dict(backbone=params.hexdigest(), tables=[
        dict(weight=digest(s.weight), momentum=digest(s.momentum), mask=digest(m))
        for s, m in zip(states, masks, strict=True)]))


def build_case(args, vocab, device, mesh, case):
    model, states, opt = build(args, vocab, device, mesh)
    if case != "fused_ddr":
        states = [ResidentTable(s) for s in states]
        for table in states:
            model.model.layers[table.layer_id].engram.embed = table
        gc.collect()
    return model, states, opt


def sample_device(device, step):
    """Sample total device use on a separate step, including non-framework allocations."""
    done = threading.Event()
    samples = []

    def poll():
        torch.npu.set_device(device)
        while not done.is_set():
            free, total = torch.npu.mem_get_info(device)
            samples.append(total - free)
            done.wait(.002)

    worker = threading.Thread(target=poll)
    worker.start()
    try:
        step()
    finally:
        done.set()
        worker.join()
    return gather(dict(samples=len(samples), min_bytes=min(samples), max_bytes=max(samples)))


def run_case(args, vocab, mesh, train, case, capture):
    from benchmark_sinkhorn_offload_training import update_shard
    from compare_sinkhorn_tilelang_training import train_step
    from profile_sinkhorn_focus import profiler
    mode = CASES[case]
    host = case == "fused_ddr"
    model, states, opt = build_case(args, vocab, train[0][0].device, mesh, case)

    def update(state):
        return state.update(mode) if host else update_shard(state, mode)

    def trace(state):
        if state is not states[0]:
            return update(state)
        torch.npu.synchronize()
        with profiler(args.output / case) as prof:
            if host:
                mask = state.update(mode, trace=prof is not None)
            else:
                with torch.profiler.record_function("Engram/SinkhornMomentum"):
                    mask = update_shard(state, mode)
            torch.npu.synchronize()
            if prof is not None:
                prof.step()
        return mask

    records = []
    for i, (ids, _) in enumerate(train[:args.steps], 1):
        mem = {}
        loss, upd, wall, _, masks = train_step(model, states, opt, ids, mode, None, table_update=update,
                                               memory_log=mem)
        if not math.isfinite(loss):
            raise RuntimeError(f"Invalid loss in {case} step {i}")
        records.append(dict(step=i, loss=loss, step_ms=wall, update_ms=upd, **mem))
        if i == args.steps:
            final = signature(model, states, masks)
        del masks
    result = dict(case=case, rows_per_rank=states[0].weight.shape[0], records=records, final=final)
    if args.sample_device:
        result["device_usage"] = sample_device(train[-1][0].device, lambda: train_step(
            model, states, opt, train[-1][0], mode, None, table_update=update))
    elif capture:
        train_step(model, states, opt, train[-1][0], mode, None, table_update=trace)
    return result


def summarize(report):
    summary = {}
    for case in CASES:
        runs = [r["records"][report["warmup"]:] for r in report["runs"] if r["case"] == case]
        if not runs:
            continue
        rows = [sample for run in runs for sample in run]
        values = dict(n=len(rows), allocated=max(r["allocated"] for r in rows),
                      reserved=max(r["reserved"] for r in rows),
                      update_allocated=max(r["update_allocated"] for r in rows),
                      before_update=max(r["before_update_allocated"] for r in rows),
                      targets_per_s=report["targets_per_step"] * 1000 / mean(r["step_ms"] for r in rows))
        for key in ("step_ms", "update_ms"):
            data = sorted(r[key] for r in rows)
            values[key] = dict(p50=median(data), p95=data[math.ceil(.95 * len(data)) - 1],
                               run_p50=[median(r[key] for r in run) for run in runs])
        summary[case] = values
    return summary


def main():
    import tilelang
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--warmup", type=int, default=6)
    diagnostics = p.add_mutually_exclusive_group()
    diagnostics.add_argument("--trace", action="store_true", help="Profile layer 1 on a separate step after timing")
    diagnostics.add_argument("--sample-device", action="store_true", help="Poll total card use on a separate step")
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False)
    args = p.parse_args()
    if not 0 <= args.warmup < args.steps:
        p.error("Need at least one measured step")
    if (args.output / "results.json").exists():
        p.error("Choose a new output directory")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        ranks = dist.get_world_size()
        if ranks not in (1, 2, 4):
            raise ValueError("Use one, two or four local ranks")
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps + int(args.trace or args.sample_device))
        args.output.mkdir(parents=True, exist_ok=True)
        report = dict(seed=args.seed, ranks=dist.get_world_size(), cards=visible_devices(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, tilelang=tilelang.__version__,
                      device=torch.npu.get_device_name(), recipe=RECIPE, weight_step=WEIGHT_STEP, width=WIDTH,
                      steps=args.steps, warmup=args.warmup, targets_per_step=args.batch * args.length * ranks,
                      cpu_affinity=gather(sorted(os.sched_getaffinity(0))),
                      trace_step=args.steps + 1 if args.trace else None,
                      train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                      runs=[], passed=False)
        for i, case in enumerate([*CASES, *reversed(CASES)]):
            gc.collect()
            torch.npu.empty_cache()
            if dist.get_rank() == 0:
                print(i + 1, case, flush=True)
            run = run_case(args, vocab, mesh, train, case, args.trace and i < len(CASES))
            report["runs"].append(run)
            ref = report["runs"][0]
            run["same_loss"] = all(a["loss"] == b["loss"] for a, b in zip(run["records"], ref["records"], strict=True))
            run["same_final"] = run["final"] == ref["final"]
            report["summary"] = summarize(report)
            if dist.get_rank() == 0:
                (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report["summary"][case], run["same_loss"], run["same_final"], flush=True)
        report["passed"] = all(r["same_loss"] and r["same_final"] for r in report["runs"])
        if not report["passed"]:
            raise RuntimeError("Loss or final state differed; inspect results.json")
        if dist.get_rank() == 0:
            (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
