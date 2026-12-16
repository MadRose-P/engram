"""Compare continuous four-rank training using official and lower-memory Sinkhorn updates."""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
import tilelang

from benchmark_sinkhorn_tilelang_memory import RECIPE, WIDTH, step as update_table
from compare_sinkhorn_training import ROWS, batch, build
from fsdp_turbo.ops.registry import set_ops_backend_config

CASES = (
    ("baseline", None),
    ("chunked_writeback", 65_536),
    ("recompute", 65_536),
    ("fused_recompute", 131_072),
    ("baseline_repeat", None),
)


def gather(value):
    output = value.new_empty((dist.get_world_size() * value.shape[0], *value.shape[1:]))
    dist.all_gather_into_tensor(output, value.contiguous())
    return output


class DeviceEmbedding(torch.nn.Module):
    """Expose the small model's hash buckets in an evenly spaced, row-sharded HBM table."""

    def __init__(self, physical_rows, logical_rows, seed, device, host_state=False):
        super().__init__()
        self.rank = dist.get_rank()
        self.ranks = dist.get_world_size()
        self.logical_local_rows = logical_rows // self.ranks
        self.row_stride = physical_rows // self.logical_local_rows
        self.slots = torch.arange(self.logical_local_rows, device=device, dtype=torch.int32)
        self.row_indices = self.slots.long() * self.row_stride
        generator = torch.Generator().manual_seed(seed + self.rank)
        initial = torch.randn(self.logical_local_rows, WIDTH, generator=generator) * 0.02
        storage = torch.device("cpu") if host_state else device
        self.storage_indices = self.row_indices.to(storage)
        self.initial_bytes = initial.to(torch.float8_e4m3fn).view(torch.uint8).to(storage)
        # Keep rank-local W/M in state_dict just as a training checkpoint requires.
        self.register_buffer("weight", torch.zeros((physical_rows, WIDTH), dtype=torch.uint8,
                                                   device=storage, pin_memory=host_state))
        self.weight.index_copy_(0, self.storage_indices, self.initial_bytes)
        self.register_buffer("momentum", torch.zeros_like(self.weight, dtype=torch.float32, pin_memory=host_state))
        self.register_buffer("gradient", torch.empty(self.weight.shape, dtype=torch.bfloat16, device=device),
                             persistent=False)

    def forward(self, ids):
        local_ids = ids.flatten().to(torch.int32)
        global_ids = gather(local_ids)
        owners = global_ids.remainder(self.ranks)
        slots = torch.div(global_ids, self.ranks, rounding_mode="floor").to(torch.int32)
        is_owned = owners == self.rank
        indices = (slots * self.row_stride).to(self.weight.device)
        raw = self.weight.index_select(0, indices).to(ids.device)
        rows = raw.view(torch.float8_e4m3fn).float()
        rows.masked_fill_(~is_owned[:, None], 0)
        dist.all_reduce(rows)
        local_rows = rows.narrow(0, self.rank * local_ids.numel(), local_ids.numel())
        if torch.is_grad_enabled():
            self.lookup = local_rows.detach().requires_grad_()
            self.routes = (self.slots[:, None] == slots) & is_owned
            local_rows = self.lookup
        return local_rows.view(*ids.shape, WIDTH)

    @torch.no_grad()
    def collect_gradient(self):
        contributions = gather(self.lookup.grad)
        # Each logical owner row gets a stable sum of its requesting ranks' gradients.
        logical = self.routes.float().mm(contributions) / self.ranks
        self.gradient.zero_()
        self.gradient.index_copy_(0, self.row_indices, logical.to(torch.bfloat16))
        del self.lookup, self.routes
        return self.gradient

    def snapshot(self, keep):
        logical_weight = self.weight.index_select(0, self.storage_indices)
        logical_momentum = self.momentum.index_select(0, self.storage_indices)
        logical_mask = keep.index_select(0, self.row_indices)
        changed = (logical_weight != self.initial_bytes).sum()
        unexpected_kept = keep.sum() - logical_mask.sum()
        return (logical_weight.cpu(), logical_momentum.cpu(), logical_mask.cpu(),
                changed.item(), unexpected_kept.item())


def build_trajectory(args, device, host_state=False):
    model, _, _ = build(None, args.seed, layers=args.layers, engram_layers=args.engram_layers,
                        dim=args.dim, sequence_length=args.sequence_length,
                        hash_vocab=449 if len(args.engram_layers) > 1 else 479)
    set_ops_backend_config({"mhc_pre_sinkhorn_premix": "eager", "mhc_post": "eager"})
    modules = [model.model.layers[layer_id].engram for layer_id in args.engram_layers]
    sizes = [module.embed.num_embeddings for module in modules]
    for module in modules:
        module.embed = torch.nn.Identity()
    model.to(device)
    tables = []
    for index, (module, size) in enumerate(zip(modules, sizes, strict=True)):
        table = DeviceEmbedding(args.rows, size, args.seed + 8192 * index, device, host_state)
        module.embed = table
        tables.append(table)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0, foreach=False)
    return model, tables, optimizer


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    loss = torch.stack([model(input_ids=ids, labels=ids).loss.float() for ids in batches]).mean()
    dist.all_reduce(loss)
    return loss.item() / dist.get_world_size()


def train_step(model, tables, optimizer, ids, mode, chunk_rows, table_update=None, memory_log=None):
    dist.barrier()
    torch.npu.synchronize()
    if memory_log is not None:
        torch.npu.reset_peak_memory_stats()
    started = time.perf_counter_ns()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    for table in tables:
        table.collect_gradient()
    for parameter in model.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad)
            parameter.grad.div_(dist.get_world_size())
    torch.npu.synchronize()
    resident = torch.npu.memory_allocated()
    if memory_log is not None:
        before_update = torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved()
    table_allocated = []
    table_reserved = []
    torch.npu.reset_peak_memory_stats()
    update_started = time.perf_counter_ns()
    with torch.no_grad():
        keep = []
        for table in tables:
            if table_allocated:
                torch.npu.reset_peak_memory_stats()
            if table_update is None:
                mask = update_table(mode, (table.weight.view(torch.float8_e4m3fn), table.momentum,
                                           table.gradient), chunk_rows)
            else:
                mask = table_update(table)
            keep.append(mask)
            if memory_log is not None:
                table_allocated.append(torch.npu.max_memory_allocated())
                table_reserved.append(torch.npu.max_memory_reserved())
    torch.npu.synchronize()
    updated = time.perf_counter_ns()
    update_peak = max([torch.npu.max_memory_allocated(), *table_allocated])
    extra_bytes = update_peak - resident
    if memory_log is not None:
        update_reserved = max([torch.npu.max_memory_reserved(), *table_reserved])
    optimizer.step()
    torch.npu.synchronize()
    completed = time.perf_counter_ns()
    if memory_log is not None:
        peaks = torch.tensor([max(before_update[0], update_peak, torch.npu.max_memory_allocated()),
                              max(before_update[1], update_reserved, torch.npu.max_memory_reserved()),
                              resident, update_peak, update_reserved, *table_allocated], device=ids.device)
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        allocated, reserved, before, update_allocated, update_reserved, *by_table = peaks.tolist()
        memory_log.update(allocated=allocated, reserved=reserved, before_update_allocated=before,
                          update_allocated=update_allocated, update_reserved=update_reserved,
                          table_allocated=by_table)
    values = loss.detach().float()
    dist.all_reduce(values)
    measurements = torch.tensor([updated - update_started, completed - started, extra_bytes], device=ids.device)
    dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
    update_ns, step_ns, extra_bytes = measurements.tolist()
    return values.item() / dist.get_world_size(), update_ns / 1e6, step_ns / 1e6, extra_bytes, keep


def compare(snapshot, reference, device):
    weight, momentum, keep, changed, unexpected_kept = snapshot
    active = keep.count_nonzero().item()
    if reference is None:
        counts = [0, 0, changed, unexpected_kept, active]
        momentum_error = 0.0
    else:
        ref_weight, ref_momentum, ref_keep, _, _ = reference
        counts = [(weight != ref_weight).sum().item(), (keep != ref_keep).sum().item(),
                  changed, unexpected_kept, active]
        momentum_error = (momentum - ref_momentum).abs().max().item()
    counts = torch.tensor(counts, device=device)
    error = torch.tensor(momentum_error, device=device)
    dist.all_reduce(counts)
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    diff_bytes, diff_rows, changed_bytes, unexpected_rows, active_rows = counts.tolist()
    return dict(weight_diff_bytes=diff_bytes, mask_diff_rows=diff_rows,
                changed_bytes=changed_bytes, unexpected_kept_rows=unexpected_rows, active_rows=active_rows,
                momentum_max_abs=error.item())


def run(args, device):
    rank = dist.get_rank()
    train_rng = torch.Generator().manual_seed(8451 + rank)
    eval_rng = torch.Generator().manual_seed(195 + rank)
    batches = [batch(train_rng, args.sequence_length).to(device) for _ in range(args.steps)]
    eval_batches = [batch(eval_rng, args.sequence_length).to(device) for _ in range(4)]
    result = dict(rows_per_rank=args.rows, width=WIDTH, ranks=dist.get_world_size(),
                  devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), recipe=RECIPE,
                  steps=args.steps, timing_warmup=args.warmup, seed=args.seed,
                  eval_every=args.eval_every, model_layers=args.layers, engram_layers=args.engram_layers, model_width=args.dim, logical_rows_per_table=ROWS, logical_rows=ROWS,
                  local_batch_size=batches[0].size(0), sequence_length=batches[0].size(1),
                  eval_batches_per_rank=len(eval_batches), device=torch.npu.get_device_name(),
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  torch=str(torch.__version__), torch_npu=torch_npu.__version__,
                  tilelang=tilelang.__version__, runs=[])
    references = []
    cases = CASES
    if args.writeback:
        cases = (("baseline", None), ("fused_recompute", 131_072),
                 ("fused_writeback", 131_072), ("fused_prepare_writeback", 131_072),
                 ("baseline_repeat", None))
    for mode, chunk_rows in cases:
        if args.alternate_chunks and chunk_rows is not None:
            chunk_rows = 65_536 if chunk_rows == 131_072 else 131_072
        if rank == 0:
            print(f"Training {mode} for {args.steps} steps", flush=True)
        model, tables, optimizer = build_trajectory(args, device)
        initial_eval = evaluate(model, eval_batches)
        records = []
        run_result = dict(mode=mode, chunk_rows=chunk_rows, initial_eval=initial_eval, records=records)
        result["runs"].append(run_result)
        kernel_mode = "baseline" if mode == "baseline_repeat" else mode
        for index, ids in enumerate(batches):
            loss, update_ms, step_ms, extra_bytes, keep = train_step(model, tables, optimizer, ids, kernel_mode, chunk_rows)
            eval_loss = evaluate(model, eval_batches) if (index + 1) % args.eval_every == 0 or index + 1 == args.steps else None
            snapshots = [table.snapshot(mask) for table, mask in zip(tables, keep, strict=True)]
            del keep
            reference = references[index] if mode != "baseline" else None
            table_metrics = [compare(snap, reference[i] if reference is not None else None, device)
                             for i, snap in enumerate(snapshots)]
            metrics = dict(table_metrics[0])
            for later in table_metrics[1:]:
                for key in metrics:
                    if key == "momentum_max_abs":
                        metrics[key] = max(metrics[key], later[key])
                    else:
                        metrics[key] += later[key]

            if mode == "baseline":
                references.append(snapshots)
            if not math.isfinite(loss) or (eval_loss is not None and not math.isfinite(eval_loss)):
                raise RuntimeError(f"Non-finite loss at step {index + 1} for {mode}")
            records.append(dict(step=index + 1, loss=loss, eval_loss=eval_loss,
                                engram_ms=update_ms, step_ms=step_ms, update_extra_bytes=extra_bytes, **metrics))
            if rank == 0 and ((index + 1) % 16 == 0 or index + 1 == args.steps):
                print(records[-1], flush=True)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
        timed = records[args.warmup:]
        for key in ("engram_ms", "step_ms"):
            values = sorted(r[key] for r in timed)
            run_result[f"{key}_p50"] = statistics.median(values)
            run_result[f"{key}_p95"] = values[math.ceil(0.95 * len(values)) - 1]
        if rank == 0:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        del optimizer, model, tables
        torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1541)
    parser.add_argument("--writeback", action="store_true", help="Compare the fused updates to both controls")
    parser.add_argument("--multilayer", action="store_true", help="Six backbone layers and two full-sized Engram tables")
    parser.add_argument("--alternate-chunks", action="store_true",
                        help="Measure the other previously benchmarked block size for each optimization")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.layers, args.dim, args.sequence_length, args.engram_layers = (
        (6, 128, 64, (1, 4)) if args.multilayer else (2, 32, 16, (1,))
    )
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if not 0 <= args.warmup < args.steps or args.rows < ROWS // 4 or args.eval_every < 1:
        parser.error("invalid row count, warmup or evaluation interval")
    dist.init_process_group("hccl", device_id=device)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("This training comparison requires four devices")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
