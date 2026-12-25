"""Paired PTB experiment: change only the incoming T4 copies of the single-slot pipeline."""
import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
import torch_npu

from benchmark_sinkhorn_backends import barriers
from benchmark_sinkhorn_mapped import CHUNK, mapped, setup
from benchmark_sinkhorn_overlap import Pipeline, summarize
from compare_sinkhorn_placement import gather, signature
from fsdp_turbo.training.clip_grads import clip_grad_norm
from sinkhorn_update import WEIGHT_STEP
from validate_sinkhorn_ptb import batches, build, corpus, digest


class MappedPipeline(Pipeline):
    """No optimizer operation in the copy kernel. The slot-free event still owns reuse."""

    def register(self, stack):
        self.cores = torch.npu.get_device_properties(self.first.gradient.device).cube_core_num * 2
        self.lib = setup()
        self.mapping = {x.data_ptr(): stack.enter_context(mapped(x))
                        for x in (self.last.weight, self.last.momentum)}

    def load_block(self, device, incoming, block):
        dst = device[block]
        base = incoming.data_ptr()
        addr = self.mapping[base] + (incoming[block].data_ptr() - base)
        self.lib.copyMapped(self.cores, self.upload.npu_stream, addr, dst.data_ptr(), dst.nbytes)


def clipped_gradients(model, states):
    # The small model uses replicated dense gradients and owner-routed sparse sums.
    # Normalize each once, before computing their *common* norm. The host table's
    # custom handler owns sparse replica reduction and clipping, not the copy kernel.
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad)
            p.grad.div_(dist.get_world_size())
    for s in states:
        s.table.scale_pending_sparse_grad(1.0 / dist.get_world_size())
    norm = clip_grad_norm(model, max_norm=1.0, norm_type=2.0)
    if not math.isfinite(norm):
        raise ValueError("Nonfinite gradient norm")
    for s in states:
        grad = s.table.pending_sparse_grad()
        s.gradient.zero_()
        if grad is not None:
            s.gradient.index_copy_(0, grad.indices()[0].to(s.gradient.device),
                                   grad.values().to(s.gradient.device, dtype=torch.bfloat16))
    return norm


def table_digest(states):
    return [[digest(s.weight), digest(s.momentum), digest(s.table.weight)] for s in states]


def train_window(model, states, opt, pipe, train, warmup):
    records, losses, norms = [], [], []
    model.train()
    for i, (ids, _) in enumerate(train):
        if i in (0, warmup):
            barriers()
            torch.npu.reset_peak_memory_stats()
            window = perf_counter_ns()
        start = perf_counter_ns()
        record = {}
        opt.zero_grad(set_to_none=True)
        for s in states:
            s.table.clear_sparse_gradient()
        for j, part in enumerate(ids.chunk(2)):
            loss = model(input_ids=part, labels=part).loss * 0.5
            if j == 0:
                pipe.prefetch(WEIGHT_STEP, record)
            loss.backward()
            losses.append(loss.detach())
        norms.append(clipped_gradients(model, states))
        torch.npu.current_stream().synchronize()
        ready = perf_counter_ns()
        opt.step()
        masks = pipe.submit()
        for s in states:
            s.table.mark_sparse_step_complete()
        torch.npu.current_stream().synchronize()
        if i + 1 in (warmup, len(train)):
            pipe.drain()
        stop = perf_counter_ns()
        record.update(step_ms=(stop - start) / 1e6, after_grad_ms=(stop - ready) / 1e6)
        pipe.timings(record)
        records.append(record)
    elapsed = (stop - window) / 1e6
    ranks = gather(dict(records=records, elapsed_ms=elapsed, allocated=torch.npu.max_memory_allocated(),
                        reserved=torch.npu.max_memory_reserved(), cpus=sorted(os.sched_getaffinity(0))))
    values = torch.stack(losses).float().reshape(-1, 2).sum(1)
    dist.all_reduce(values)
    return dict(ranks=ranks, losses=values.div_(dist.get_world_size()).tolist(), norms=norms,
                final=signature(model, states, masks), lookup=gather([digest(s.table.weight) for s in states]))


@torch.no_grad()
def check_after_drain(states, pipe):
    for s in states:
        for offset in range(0, len(s.weight), 65536):
            sl = slice(offset, offset + 65536)
            expected = s.weight[sl].view(torch.float8_e4m3fn).float().bfloat16()
            if not torch.equal(expected, s.table.weight[sl]):
                raise ValueError("Stale lookup after drain")

    # An authorized prefetch followed by a cancelled step must be read-only.
    before = table_digest(states)
    pipe.prefetch(WEIGHT_STEP, {})
    pipe.ready.synchronize()
    if before != table_digest(states):
        raise ValueError("Prefetch mutated persistent state")

    # Separate from training: force visible FP8 writes, including a second
    # reuse of host buffers after D2H, and compare the two paths' final states.
    for _ in range(2):
        for s in states:
            s.gradient.zero_()
            s.gradient[:256].copy_(torch.eye(256, device=s.gradient.device, dtype=torch.bfloat16))
        pipe.prefetch(0.025, {})
        pipe.submit()
        pipe.drain()
    after = table_digest(states)
    if not all(a[0] != b[0] and a[1] != b[1] and a[2] != b[2] for a, b in zip(before, after, strict=True)):
        raise ValueError("Positive control did not move both tables")
    return gather(after)


def replay(args, vocab, device, mesh, train, kind):
    model, states, opt = build(args, vocab, device, mesh)
    cls = Pipeline if kind == "dma" else MappedPipeline
    with ExitStack() as stack:
        pipe = cls(states, CHUNK, "ascendc")
        stack.callback(pipe.close)
        if kind == "mapped":
            pipe.register(stack)
        stack.callback(pipe.drain)
        result = train_window(model, states, opt, pipe, train, args.warmup)
        result.update(kind=kind, summary=summarize(result, args.warmup), control=check_after_drain(states, pipe))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reverse", action="store_true", help="Measure the mapped copy first")
    p.set_defaults(seed=1541, rows=3_000_000, length=128, batch=4, row_counts=False, steps=36, warmup=6)
    args = p.parse_args(sys.argv[2:])
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group("hccl", device_id=device)
    try:
        barriers()
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps)
        report = dict(cards=visible_devices(), warmup=args.warmup, steps=args.steps, microbatches=2,
                      max_norm=1.0, seed=args.seed, weight_step=WEIGHT_STEP, runs=[], passed=False)
        for kind in (("mapped", "dma") if args.reverse else ("dma", "mapped")):
            gc.collect()
            torch.npu.empty_cache()
            if not dist.get_rank():
                print("PTB", kind, flush=True)
            run = replay(args, vocab, device, mesh, train, kind)
            report["runs"].append(run)
            if not dist.get_rank():
                print(kind, run["summary"], max(run["norms"]), flush=True)
        a, b = report["runs"]
        for key in ("losses", "norms", "final", "lookup", "control"):
            if a[key] != b[key]:
                raise ValueError(f"DMA vs mapped: {key} differs")
        if not all(map(math.isfinite, a["losses"])):
            raise ValueError("Nonfinite loss")
        barriers()
        if not dist.get_rank():
            report["passed"] = True
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
            print("PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
