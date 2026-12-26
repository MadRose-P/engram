"""Measure FSDPTurbo's unmodified host EngramOptimizer in our six-layer PTB harness."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from importlib.metadata import version

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
import yaml
import fsdp_turbo
from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import (
    ActiveRowAdam, EngramSchedulerContainer, register_engram_optimizers,
)
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import host_engram_tables
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.training.clip_grads import clip_grad_norm
from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_turbo.training.factories import OptimizerFactory, SchedulerFactory

from benchmark_sinkhorn_overlap import summarize
from compare_sinkhorn_placement import gather
from validate_sinkhorn_ptb import batches, build_backbone, corpus, digest, initialize_table


def setup(args, vocab, device, mesh):
    model, modules, tables = build_backbone(args, vocab, device, storage=args.storage, a5=args.a5)
    if not args.a5:
        set_ops_backend_config({op: "eager" for op in
                                ("partial_rope", "engram_gate", "mhc_pre_sinkhorn_premix", "mhc_post",
                                 "sqrtsoftplus_router")})
    spans = []
    for module, table, layer in zip(modules, tables, (1, 14), strict=True):
        table.shard_(mesh)
        module.embed = table
        spans.append(initialize_table(table, args.checkpoint, layer))
    if list(host_engram_tables(model)) != tables or len(tables) != 2:
        raise RuntimeError("Expected both original host tables")
    register_engram_optimizers(OptimizerFactory)
    options = dict(dense_optimizer_type="AdamW", lr=0.0005, weight_decay=0.0, foreach=False)
    if args.a5:
        cfg = args.a5["optimizer"]
        options = dict(dense_optimizer_type=cfg["optimizer_type"], lr=float(cfg["lr"]),
                       weight_decay=cfg["weight_decay"], betas=(cfg["adam_beta1"], cfg["adam_beta2"]),
                       eps=float(cfg["adam_epsilon"]))
    opt = OptimizerFactory.create("EngramOptimizer", model, tables, **options)
    scheduler = None
    if args.a5:
        scheduler = EngramSchedulerContainer([
            SchedulerFactory.create(cfg["lr_scheduler_type"], optimizer, T_max=args.steps,
                                    eta_min=float(cfg["min_lr"])) for optimizer in opt.checkpoint_optimizers
        ])
    if not isinstance(opt.sparse_optimizer, ActiveRowAdam):
        raise RuntimeError("Expected upstream ActiveRowAdam")
    return model, opt, spans, scheduler


def audit_a5(config, tables):
    """Read the pinned dispatch cache after the run; do not wrap the timed operations."""
    from fsdp_turbo.ops import registry
    from cann_ops_transformer import ElasticBuffer
    used = {}
    for name, requested in config["ops"].items():
        for device, fn in registry._CALLABLE_CACHE.get(name, {}).items():
            impls = registry._BACKEND_REGISTRY[name].get(requested, {})
            if fn is not impls.get(device, impls.get("*")):
                raise RuntimeError(f"Unexpected backend for {name}: {fn}")
            used[name] = dict(backend=requested, function=fn.__module__ + "." + fn.__name__)
    required = {"mhc_pre_sinkhorn_premix", "mhc_post", "partial_rope", "sparse_flash_mla", "engram_gate"}
    if not required.issubset(used):
        raise RuntimeError(f"Missing A5 calls: {required.difference(used)}, observed {used}")
    for t in tables:
        if not t._elastic_buffers or not all(isinstance(b, ElasticBuffer) and b._with_grad
                                             for b in t._elastic_buffers.values()):
            raise RuntimeError("Active ElasticBuffer training backend required")
    return dict(used=used, capacity=[sorted(t._elastic_buffers) for t in tables])


def check_tables(opt, initial, steps):
    checks = []
    for table, before in zip(opt.tables, initial, strict=True):
        w = table.weight
        state = opt.sparse_optimizer.state[w]
        moments = [state["exp_avg"], state["exp_avg_sq"]]
        if (state["step"] != steps or w.device.type != "cpu" or w.dtype != torch.bfloat16
                or any(x.device.type != "cpu" or x.dtype != torch.float32 or x.shape != w.shape for x in moments)
                or table.pending_sparse_grad() is not None):
            raise RuntimeError("Wrong sparse state or pending gradient")
        after = digest(w)
        if after == before:
            raise RuntimeError("Host weight unchanged over the entire run")
        checks.append(dict(layer=table.layer_id, rows=len(w), weight_bytes=w.nbytes,
                           moments_bytes=sum(x.nbytes for x in moments), pinned=w.is_pinned(),
                           initial=before, final=after, steps=state["step"]))
    return checks


def measure(args, model, opt, train, spans, scheduler):
    model.train()
    initial = [digest(t.weight) for t in opt.tables]
    records, losses = [], []
    world = dist.get_world_size()
    for i, (ids, _) in enumerate(train):
        if i in (0, args.warmup):
            torch.accelerator.synchronize()
            dist.barrier()
            torch.accelerator.synchronize()
            torch.accelerator.reset_peak_memory_stats()
            window = perf_counter_ns()
        start = perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        # The small harness replicates the backbone. Host gradients already sum
        # routed contributions from all VP ranks, so average them only once.
        for t in opt.tables:
            t.scale_pending_sparse_grad(1.0 / world)
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad.div_(world)
        norm = clip_grad_norm(model, max_norm=args.max_norm, norm_type=2.0) if args.clip else None
        torch.accelerator.current_stream().synchronize()
        ready = perf_counter_ns()
        opt.step()
        if scheduler is not None:
            scheduler.step()
        torch.accelerator.current_stream().synchronize()
        stop = perf_counter_ns()
        records.append(dict(step=i+1, step_ms=(stop-start)/1e6, after_grad_ms=(stop-ready)/1e6,
                            grad_norm=norm))
        losses.append(loss.detach())
        del loss
    allocated = torch.accelerator.max_memory_allocated()
    reserved = torch.accelerator.max_memory_reserved()
    values = torch.stack(losses).float()
    dist.all_reduce(values)
    losses = values.div_(world).tolist()
    if not all(map(math.isfinite, losses)) or (args.clip and not all(math.isfinite(r["grad_norm"]) for r in records)):
        raise RuntimeError("Nonfinite training values")
    audit = audit_a5(args.a5, opt.tables) if args.a5 else None
    checks = check_tables(opt, initial, len(train))
    ranks = gather(dict(records=records, elapsed_ms=(stop-window)/1e6, allocated=allocated, reserved=reserved,
                        tables=checks, source_ranges=spans, cpus=sorted(os.sched_getaffinity(0)), audit=audit))
    return dict(ranks=ranks, losses=losses)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--storage", choices=("host_offload", "elastic_buffer"), default="host_offload")
    p.add_argument("--clip", action="store_true")
    p.add_argument("--a5", action="store_true", help="Require the pinned upstream A5 backends and optimizer recipe")
    p.add_argument("--original-attention", action="store_true",
                   help="Keep the original 64-wide attention with eager MLA instead of the A5 kernel")
    p.set_defaults(rows=3_000_000, steps=36, warmup=6, batch=4, length=128, seed=1541)
    args = p.parse_args(sys.argv[2:])
    if args.output.exists():
        p.error("Use a new output path")
    repo = Path(fsdp_turbo.__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != "1151be92ba7eaf894744f61f1206b36f93b927ba":
        p.error("Expected Ascend/FSDPTurbo main at 1151be9 on PYTHONPATH")
    args.max_norm = 1.0
    if args.original_attention and not args.a5:
        p.error("--original-attention requires --a5")
    args.attention_dim = 64
    args.rope_dim, args.window = 32, args.length + 1
    if args.a5:
        config_file = repo / "examples/deepseek_v41/config_A5.yaml"
        args.a5 = yaml.safe_load(config_file.read_text())
        if args.original_attention:
            args.a5["ops"]["sparse_flash_mla"] = "eager"
        else:
            shape = json.loads((config_file.parent / args.a5["model"]["config_path"]).read_text())
            args.attention_dim, args.rope_dim = shape["head_dim"], shape["rope_head_dim"]
            args.window = shape["window_size"]
        args.storage = args.a5["model"]["engram_storage_backend"]
        args.max_norm = float(args.a5["optimizer"]["clip_grad"])
        args.clip = True
        if args.storage != "elastic_buffer" or args.a5["run"]["gradient_accumulation_steps"] != 1:
            p.error("Unexpected A5 recipe")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    backend = set_accelerator_compatible(torch.get_device_module(device))
    torch.accelerator.set_device(device)
    torch.use_deterministic_algorithms(args.a5["run"]["deterministic"] if args.a5 else True, warn_only=True)
    dist.init_process_group(backend, device_id=device)
    try:
        dist.barrier()
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "npu")
        vocab, splits = corpus(args.ptb)
        train = batches(splits["train"], args.batch, args.length, device, args.steps)
        model, opt, spans, scheduler = setup(args, vocab, device, mesh)
        if not dist.get_rank():
            print(commit, args.storage, args.clip, [t.local_rows for t in opt.tables], flush=True)
        run = measure(args, model, opt, train, spans, scheduler)
        if not dist.get_rank():
            summary = summarize(run, args.warmup)
            report = dict(commit=commit, storage=args.storage, clip_grad=args.max_norm if args.clip else None,
                          depth=6, layers=[1, 4], attention_dim=args.attention_dim, rope_dim=args.rope_dim,
                          window_size=args.window,
                          seed=args.seed, warmup=args.warmup, steps=args.steps,
                          targets_per_step=args.batch*args.length*dist.get_world_size(),
                          rows_per_rank=opt.tables[0].local_rows, cards=visible_devices(),
                          device=torch.accelerator.get_device_name(), torch=str(torch.__version__),
                          torch_npu=version("torch-npu"), torch_threads=torch.get_num_threads(),
                          train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                          optimizer="EngramOptimizer(AdamW, ActiveRowAdam)",
                          lr=float(args.a5["optimizer"]["lr"]) if args.a5 else 0.0005,
                          betas=opt.sparse_optimizer.param_groups[0]["betas"],
                          summary=summary, run=run, passed=True)
            if args.a5:
                report.update(a5_yaml_sha256=hashlib.sha256(config_file.read_bytes()).hexdigest(),
                              ops=args.a5["ops"], head_compute_dtype=args.a5["model"]["head_compute_dtype"],
                              optimizer_config=args.a5["optimizer"], python=sys.version.split()[0],
                              packages={k: version(k) for k in ("transformers", "triton-ascend", "cann-ops-transformer")})
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
            print(summary, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
