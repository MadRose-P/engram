"""Compare native VP8 host optimizers on the unscaled table in the upstream A5 10-layer example."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from benchmark_fsdp_a5_trainer import MeasuredTrainer, gather, register_experiment_backend, summarize, visible_devices
import fsdp_turbo
import torch
import torch.distributed as dist
import yaml
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml


def check_updates(opt, table):
    """Replay only the rows touched in this step; cloning an entire VP shard would cost 74 GB."""
    from sinkhorn_update import update

    checks = []
    weight = table.weight
    device = torch.device(table.mesh.device_type)

    @torch.no_grad()
    def reference(optimizer, args, kwargs):
        grad, = kwargs["sparse_gradients"]
        grad = grad.coalesce()
        rows = grad.indices()[0]
        before = weight[rows]
        state = optimizer.state.get(weight)
        moment = state["momentum"][rows] if state else torch.zeros_like(before, dtype=torch.float32)
        w = before.to(device).to(torch.float8_e4m3fn)
        m = moment.to(device)
        g = grad.values().to(device=device, dtype=torch.bfloat16).contiguous()
        keep = update(w, m, g, backend="official", group=table.mesh.get_group(),
                      global_rows=table.logical_num_embeddings, weight_step=optimizer.param_groups[0]["lr"])
        expected = torch.where(keep[:, None], w.bfloat16(), before.to(device)).cpu()
        zero = (g == 0).all(dim=1)
        pending.append((rows, expected, m.cpu(), int(zero.sum()), int(keep.sum()), int((zero & keep).sum())))

    @torch.no_grad()
    def compare(optimizer, args, kwargs):
        rows, expected, moment, zeros, kept, zeros_kept = pending.pop()
        state = optimizer.state[weight]
        assert torch.equal(weight[rows].view(torch.int16), expected.view(torch.int16))
        assert torch.equal(state["momentum"][rows].view(torch.int32), moment.view(torch.int32))
        checks.append(dict(step=state["step"], rows=len(rows), zero_rows=zeros, kept=kept, zero_kept=zeros_kept))

    pending = []
    opt.register_step_pre_hook(reference)
    opt.register_step_post_hook(compare)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--timing", choices=("operator", "parts", "collectives"))
    parser.add_argument("--sinkhorn", action="store_true")
    parser.add_argument("--check-updates", action="store_true", help="Replay the same gradients; omit timings")
    parser.add_argument("--replay", action="store_true", help="Compare both device outputs and host writes")
    parser.add_argument("--sinkhorn-backend", choices=("ascendc", "tilelang", "triton"), default="ascendc")
    args = parser.parse_args()
    if args.check_updates and not (args.sinkhorn and args.sinkhorn_backend != "tilelang"):
        parser.error("--check-updates requires the fused Sinkhorn run")
    if args.replay:
        if args.timing or args.check_updates or not args.sinkhorn or args.sinkhorn_backend == "tilelang":
            parser.error("--replay requires a fused run without timing or other checks")
        register_experiment_backend("tilelang")
    args.warmup = 10 if args.steps >= 14 or args.timing else 2
    if args.timing and (args.check_updates or not args.sinkhorn or (args.steps - args.warmup) % 4):
        parser.error("Timed runs require Sinkhorn and complete four-step cycles after ten warmup steps")
    if args.steps <= args.warmup:
        parser.error("Expected at least one measured step after warmup")
    if args.output.exists() or int(os.environ["WORLD_SIZE"]) != 8:
        parser.error("Expected eight ranks and a fresh output file")
    root = Path(fsdp_turbo.__file__).resolve().parents[1]
    src = root / "examples/deepseek_v41/config_A5.yaml"
    recipe = args.recipe = yaml.safe_load(src.read_text())
    shape = src.parent / recipe["model"]["config_path"]
    model_args = json.loads(shape.read_text())
    assert model_args["n_layers"] == 10 and model_args["engram_num_embeddings"] == [384006168]
    recipe["model"].update(config_path=str(shape), model_name_or_path=str(args.checkpoint),
                           tokenizer_name_or_path=str(args.checkpoint))
    if args.sinkhorn:
        register_experiment_backend(args.sinkhorn_backend)
        recipe["ops"]["sinkhorn_momentum"] = args.sinkhorn_backend
    recipe["run"]["max_steps"] = args.steps
    recipe["data"]["dataset_path"] = str(args.dataset)
    recipe["checkpoint"]["output_dir"] = str(args.output.with_suffix(".ckpts"))
    recipe["run"]["profile"]["output_dir"] = str(args.output.with_suffix(".traces"))
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "config.yaml"
        config.write_text(yaml.safe_dump(recipe))
        resolved = load_config_from_yaml(config)
        assert not resolved.model.load_pretrained_weights
        trainer = MeasuredTrainer(resolved, args)
    try:
        trainer.setup()
        opt = trainer.optimizer
        table, = opt.tables
        assert table.local_rows == 48001024 and table.mesh.size() == 8
        expected = "SinkhornMomentum" if args.sinkhorn else "ActiveRowAdam"
        assert type(opt.sparse_optimizer).__name__ == expected
        if args.check_updates:
            checks = check_updates(opt.sparse_optimizer, table)
        if args.timing:
            trainer.timer.anchor()
        trainer.train()
        if args.timing:
            trainer.timer.anchor()
            trainer.timer.close(opt.sparse_optimizer)
            for record, timings in zip(trainer.records, trainer.timer.results()[args.warmup:], strict=True):
                record["markers"] = timings
        state = opt.sparse_optimizer.state[table.weight]
        assert state["step"] == args.steps and table.pending_sparse_grad() is None
        if args.sinkhorn:
            assert trainer.audit["used"]["sinkhorn_momentum"]["backend"] == args.sinkhorn_backend
        assert len(trainer.records) == args.steps - args.warmup
        assert all(math.isfinite(r[k]) for r in trainer.records for k in ("loss", "grad_norm"))
        assert len(trainer.row_counts) == args.steps and all(len(rows) == 1 for rows in trainer.row_counts)
        ranks = gather(dict(records=trainer.records, history=trainer.history, rows=trainer.row_counts,
                            replay_checks=getattr(trainer, "replay_checks", []),
                            calibration=trainer.timer.calibration if args.timing else None,
                            elapsed_ms=trainer.elapsed, allocated=trainer.allocated, weight_bytes=table.weight.nbytes,
                            reserved=trainer.reserved, audit=trainer.audit, local_rows=table.local_rows,
                            state_bytes={k: t.nbytes for k, t in state.items() if isinstance(t, torch.Tensor)}))
        if args.check_updates:
            assert len(checks) == args.steps
            checked = gather(checks)
        if not dist.get_rank():
            report = dict(commit=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                                         text=True).strip(),
                          a5_yaml_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), model_args=model_args,
                          dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                          seed=recipe["run"]["seed"], distributed=recipe["distributed"], recipe=recipe["optimizer"],
                          steps=args.steps, warmup=args.warmup, timing=args.timing, cards=visible_devices(), optimizer=expected,
                          ops=recipe["ops"], hccl_algo=os.getenv("HCCL_ALGO", "default"),
                          summary=None if args.replay else summarize(dict(ranks=ranks), 0),
                          pretrained_weights=resolved.model.load_pretrained_weights, ranks=ranks, passed=True)
            if args.replay:
                report["passed"] = all(len(r["replay_checks"]) == args.steps and
                                       all(not any(c["errors"].values()) for c in r["replay_checks"])
                                       for r in ranks)
            if args.check_updates:
                report.pop("summary")
                report.pop("ranks")
                report["same_gradient_checks"] = checked
        torch.accelerator.synchronize()
        dist.barrier()
        for buf in table._elastic_buffers.values():
            buf.destroy()
        table._elastic_buffers.clear()
        dist.barrier()
        del table, state, opt, trainer
        gc.collect()
        torch.accelerator.synchronize()
        dist.barrier()
        if not dist.get_rank():
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
            print(report.get("summary", "Same-gradient checks passed"), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
