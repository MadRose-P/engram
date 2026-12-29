"""Replay a sparse Host Engram step with natural timing, fenced timing and device events."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist

from benchmark_sinkhorn_offload_phases import STEP, WIDTH, device_trace, digest
from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import SinkhornMomentum
from fsdp_turbo.ops.registry import register_op, set_ops_backend_config
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum
from fsdp_turbo.ops.sinkhorn_momentum._ascendc.build import load_extension
from fsdp_turbo.utils.device import set_accelerator_compatible
from sinkhorn_update import update
from tile_kernels.config import get_num_vec_cores


def official(weight, momentum, grad, step, global_rows, group):
    return update(weight, momentum, grad, backend="official", weight_step=step,
                  global_rows=global_rows, group=group)


@torch.no_grad()
def measure(opt, table, grad, backend, mode):
    device = torch.accelerator.current_accelerator()
    n = table.logical_num_embeddings
    state = opt.state[table.weight]
    wall, events = {}, {}
    start = prev = perf_counter_ns()

    def mark(name):
        nonlocal prev
        now = perf_counter_ns()
        wall[name] = (now - prev) / 1e6
        prev = now

    if mode == "native":
        opt.step(sparse_gradients=[grad])
    else:
        grad = grad.coalesce()
        rows = grad.indices()[0]
        host_w, host_m = opt._buffers(len(rows), table)
        torch.index_select(table.weight.detach(), 0, rows, out=host_w)
        mark("gather_w")
        original = host_w.to(device, non_blocking=True)
        weights = original.to(torch.float8_e4m3fn)
        mark("submit_w")
        torch.index_select(state["momentum"], 0, rows, out=host_m)
        mark("gather_m")
        momentum = host_m.to(device, non_blocking=True)
        packed = grad.values().to(device=device, dtype=torch.bfloat16).contiguous()
        torch.accelerator.synchronize()
        mark("finish_h2d")
        if mode == "event":
            keep, events = device_trace("official" if backend == "tilelang" else backend,
                                        weights, momentum, packed, n)
        else:
            keep = sinkhorn_momentum(weights, momentum, packed, STEP, n, dist.group.WORLD)
            torch.accelerator.synchronize()
        mark("device")
        host_m.copy_(momentum, non_blocking=True)
        host_w.copy_(torch.where(keep[:, None], weights.bfloat16(), original))
        mark("select_d2h")
        state["momentum"].index_copy_(0, rows, host_m)
        table.weight.index_copy_(0, rows, host_w)
        mark("scatter")
    wall["total"] = (perf_counter_ns() - start) / 1e6
    return dict(wall=wall, events=events, selected=None if mode == "native" else int(keep.sum().item()))


def cases(world):
    if world == 4:
        yield "small", 12_000_000, [1794] * 4
        yield "small_skew", 12_000_000, [1581, 1582, 1897, 1890]
        yield "short", 384_006_168, [9870] * 4
        yield "flash_mean", 384_006_168, [71299] * 4
        yield "flash_max", 384_006_168, [86933] * 4
        yield "flash_skew", 384_006_168, [52638, 60227, 75393, 85708]
    else:
        yield "flash_mean", 384_006_168, [71299] * 8
        yield "flash_skew", 384_006_168, [52638, 52638, 60227, 75398, 75393, 82277, 85719, 85708]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(sys.argv[2:])
    world = int(os.environ["WORLD_SIZE"])
    if args.output.exists() or world not in (4, 8):
        p.error("Expected 4 or 8 ranks and a fresh output path")
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        rank = dist.get_rank()
        torch.manual_seed(1541 + rank)
        register_op("sinkhorn_momentum", "tilelang", devices=("npu",))(official)
        load_extension()
        mesh = SimpleNamespace(device_type="npu", get_group=lambda: dist.group.WORLD)
        host = torch.empty((3_000_320, WIDTH), dtype=torch.bfloat16, pin_memory=True)
        table = SimpleNamespace(weight=torch.nn.Parameter(host), mesh=mesh, embedding_dim=WIDTH)
        opt = SinkhornMomentum([table], lr=STEP)
        opt.initialize_state(table.weight)
        moment = opt.state[table.weight]["momentum"]
        order = torch.randperm(len(host))
        results = []
        for name, logical, sizes in cases(world):
            table.logical_num_embeddings = logical
            count = sizes[rank]
            ids = order[:count].sort().values
            w = (torch.randn(count, WIDTH) * 0.02).bfloat16()
            m = torch.randn(count, WIDTH) * 0.02
            g = torch.randn(count, WIDTH)
            g[::128] = 0
            m[::256] = 0
            grad = torch.sparse_coo_tensor(ids[None], g, host.shape, is_coalesced=True)
            records = []
            signature = None
            for mode, runs in (("native", 12), ("fenced", 12), ("event", 8)):
                for i in range(runs + 2):
                    for impl in (("ascendc", "tilelang") if i % 2 else ("tilelang", "ascendc")):
                        set_ops_backend_config({"sinkhorn_momentum": impl})
                        host.index_copy_(0, ids, w)
                        moment.index_copy_(0, ids, m)
                        dist.barrier()
                        torch.accelerator.synchronize()
                        record = measure(opt, table, grad, impl, mode)
                        out = digest(host.index_select(0, ids), moment.index_select(0, ids))
                        if signature is None:
                            signature = out
                        if signature != out:
                            raise RuntimeError(f"Output mismatch {name=} {impl=} {mode=} {rank=} {i=}")
                        if i >= 2:
                            records.append(dict(impl=impl, mode=mode, iteration=i-2, **record))
            results.append(dict(name=name, logical_rows=logical, rows=count, records=records,
                                input_digest=digest(w, m, g, ids), output_digest=signature))
            if rank == 0:
                print("Done", name, flush=True)
        ranks = [None] * world
        dist.all_gather_object(ranks, results)
        if rank == 0:
            result = dict(cards=visible_devices(), cores=get_num_vec_cores(), ranks=ranks, warmup=2,
                          weight_step=STEP, passed=True, cpu_threads=torch.get_num_threads())
            args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
