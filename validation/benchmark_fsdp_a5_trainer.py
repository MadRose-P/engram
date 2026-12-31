"""Four-card PTB workload with the A5 example trainer, FSDPTurbo sharding and native optimizer."""
import argparse
from dataclasses import replace
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
import yaml
import fsdp_turbo
from examples.deepseek_v41.train import DeepseekV41Trainer
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import ActiveRowAdam
from benchmark_fsdp_host_ptb import audit_a5, check_tables
from benchmark_sinkhorn_overlap import summarize
from compare_sinkhorn_placement import gather
from validate_sinkhorn_ptb import batches, corpus, digest, initialize_table, ptb_model_args


def register_experiment_backend(backend):
    if backend == "ascendc":
        import fsdp_ascendc  # noqa: F401
    elif backend == "tilelang":
        import fsdp_deepseek  # noqa: F401


class MeasuredTrainer(DeepseekV41Trainer):
    """Measure the native loop without reimplementing an optimizer step."""

    def __init__(self, config, args):
        super().__init__(config=config)
        self.args = args
        self.records = []
        self.history = []
        self.row_counts = []

    def build_optimizer(self):
        opt = super().build_optimizer()

        def start(optimizer, args, kwargs):
            self.row_counts.append([0 if g is None else g._nnz() for g in kwargs["sparse_gradients"]])
            self.table_start = perf_counter_ns()

        def finish(*_):
            self.table_end = perf_counter_ns()
            self.table_ms = (self.table_end - self.table_start) / 1e6

        opt.sparse_optimizer.register_step_pre_hook(start)
        opt.sparse_optimizer.register_step_post_hook(finish)
        if getattr(self.args, "shadow", False):
            from verify_host_sinkhorn_update import attach_shadow
            self.shadow_checks = attach_shadow(opt)
        if getattr(self.args, "replay", False):
            from verify_host_sinkhorn_update import attach_replay
            self.replay_checks = attach_replay(opt)
        if getattr(self.args, "paired", False):
            from paired_sinkhorn_training import attach_pairs
            self.pairs = attach_pairs(opt, self.args.recipe["optimizer"] if self.args.compare_adam else None)
        if getattr(self.args, "timing", None):
            from sinkhorn_training_timer import TrainingTimer
            self.timer = TrainingTimer(opt.sparse_optimizer, self.args.timing, self.args.steps)
        return opt

    def _on_log_step(self, loss, grad_norm, aux_loss=None, indexer_kl=None):
        super()._on_log_step(loss, grad_norm, aux_loss, indexer_kl)
        self.history.append((self._global_step, float(loss), float(grad_norm)))
        if self._global_step == self.args.warmup:
            torch.accelerator.synchronize()
            dist.barrier()
            torch.accelerator.synchronize()
            torch.accelerator.reset_peak_memory_stats()
            self.start = self.prev = perf_counter_ns()
        elif self._global_step > self.args.warmup:
            torch.accelerator.synchronize()
            stop = perf_counter_ns()
            # Upstream Monitor resets its peaks at the beginning of *every* step.
            self.records.append(dict(step=self._global_step, step_ms=(stop-self.prev)/1e6,
                                     allocated=torch.accelerator.max_memory_allocated(),
                                     reserved=torch.accelerator.max_memory_reserved(),
                                     loss=float(loss), grad_norm=float(grad_norm), table_ms=self.table_ms))
            if getattr(self.args, "timing", None):
                self.records[-1].update(table_end_ns=self.table_end, step_end_ns=stop)
            self.prev = stop
            self.elapsed = (stop-self.start)/1e6
            if self._global_step == self.args.steps:
                self.allocated = max(r["allocated"] for r in self.records)
                self.reserved = max(r["reserved"] for r in self.records)
                self.audit = audit_a5(self.args.recipe, self.optimizer.tables)


class PTBTrainer(MeasuredTrainer):
    def build_tokenizer(self):
        vocab, splits = corpus(self.args.ptb)
        self.tokens = splits["train"]
        if self.args.input == "random":
            rng = torch.Generator().manual_seed(self.args.seed)
            size = self.args.steps * self.args.batch * self.args.length * dist.get_world_size() + 1
            self.tokens = torch.randint(len(vocab), (size,), generator=rng)
        self.input_sha256 = digest(self.tokens[:self.args.steps * self.args.batch * self.args.length * 4 + 1])
        tokenizer, model_args = ptb_model_args(self.args, vocab, storage="elastic_buffer")
        self._cached_model_args = replace(model_args, weight_grad_tile_mb=self.config.memory.weight_grad_tile_mb)
        return tokenizer

    def build_dataloader(self):
        train = batches(self.tokens, self.args.batch, self.args.length, torch.device("cpu"), self.args.steps)
        data = [{"input_ids": ids, "labels": ids} for ids, _ in train]
        return torch.utils.data.DataLoader(data, batch_size=None, num_workers=0)

    @torch.no_grad()
    def validate_ptb(self):
        """Score unseen text after the timed training window, with no updates."""
        self.model.eval()
        valid = corpus(self.args.ptb)[1]["valid"]
        losses = []
        count = 0
        for ids, mask in batches(valid, self.args.batch, self.args.length, torch.device("cpu")):
            labels = ids.clone()
            labels[:, 1:].masked_fill_(~mask, -100)
            batch = self.prepare_batch({"input_ids": ids, "labels": labels})
            loss = self.model(**batch).loss.detach().float()
            n = int(mask.sum())
            losses.append(loss * n)
            count += n
        totals = torch.stack((torch.stack(losses).sum(), loss.new_tensor(count)))
        dist.all_reduce(totals)
        total, count = totals.tolist()
        assert count == len(valid) - 1 and math.isfinite(total)
        return dict(split="valid", sha256=digest(valid), targets=int(count),
                    loss=total / count, perplexity=math.exp(total / count))


def load_recipe(args, root):
    src = root / "examples/deepseek_v41/config_A5.yaml"
    args.yaml_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    recipe = yaml.safe_load(src.read_text())
    if args.sinkhorn:
        recipe["ops"]["sinkhorn_momentum"] = args.sinkhorn_backend
    shape = json.loads((src.parent / recipe["model"]["config_path"]).read_text())
    args.attention_dim, args.rope_dim = shape["head_dim"], shape["rope_head_dim"]
    args.window = shape["window_size"]
    if args.original_attention:
        args.attention_dim, args.rope_dim, args.window = 64, 32, args.length + 1
        recipe["ops"]["sparse_flash_mla"] = "eager"
    recipe["run"].update(seed=args.seed, max_steps=args.steps)
    recipe["run"]["profile"]["enabled"] = False
    recipe["data"].update(is_multimodal=False, batch_size=args.batch, max_seq_length=args.length+1, num_workers=0)
    plan = recipe["distributed"]
    plan.update(fully_shard_parallel_size=4, expert_parallel_size=4, vocab_parallel_size=args.vp,
                vocab_data_parallel_size=4 // args.vp)
    fsdp = plan["fsdp_plan"]
    for module in ("model.vision", "model.aligner"):
        fsdp["apply_modules"].pop(module)
        for key in ("prefetch_modules", "hook_modules"):
            if module in fsdp[key]:
                fsdp[key].remove(module)
    args.recipe = recipe
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ptb.yaml"
        recipe["checkpoint"]["output_dir"] = str(args.output.resolve().parent / "checkpoints")
        path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        return load_config_from_yaml(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--eval-ptb", action="store_true", help="Score the full PTB validation split after training")
    p.add_argument("--sinkhorn", action="store_true")
    p.add_argument("--shadow", action="store_true", help="Verify every update against TileLang; timings invalid")
    p.add_argument("--paired", action="store_true", help="Compare three host optimizers; step timings invalid")
    p.add_argument("--compare-adam", action="store_true",
                   help="Replay each gradient with ActiveRowAdam, DeepSeek and fused updates; step timings invalid")
    p.add_argument("--replay", action="store_true", help="Check live device and host outputs on the same packed rows")
    p.add_argument("--timing", choices=("operator", "parts", "collectives", "probe"),
                   help="Alternate unmarked and timed training steps")
    p.add_argument("--vp", type=int, choices=(2, 4), default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--input", choices=("ptb", "random"), default="ptb")
    p.add_argument("--steps", type=int, default=36)
    p.add_argument("--sinkhorn-backend", choices=("ascendc", "tilelang", "triton"), default="triton")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--original-attention", action="store_true",
                   help="Keep the original PTB shape and use eager MLA; not the A5 attention baseline")
    p.set_defaults(seed=1541, rows=3_000_000, warmup=6, batch=4, length=128)
    args = p.parse_args(sys.argv[2:])
    if args.eval_ptb and (args.input != "ptb" or args.timing or args.replay or args.shadow or args.paired):
        p.error("--eval-ptb requires plain PTB training")
    if args.timing == "probe" and args.sinkhorn_backend != "triton":
        p.error("--timing probe instruments the fused preparation and writeback kernels")
    if args.compare_adam:
        if args.paired or (args.steps - args.warmup) % 12:
            p.error("--compare-adam replaces --paired and requires complete 12-step cycles")
        args.paired = True
    if args.replay and (not args.sinkhorn or args.sinkhorn_backend == "tilelang"
                        or args.shadow or args.paired or args.timing):
        p.error("--replay requires a standalone fused training run without timings")
    if args.replay:
        register_experiment_backend("tilelang")
    if args.timing and (not args.sinkhorn or args.paired or args.shadow or (args.steps - args.warmup) % 4):
        p.error("--timing requires a standalone Sinkhorn run with complete four-step cycles after warmup")
    if args.shadow and (not args.sinkhorn or args.sinkhorn_backend == "tilelang"):
        p.error("--shadow requires a fused Sinkhorn run")
    if args.paired:
        if args.shadow or not args.sinkhorn or args.sinkhorn_backend != "triton":
            p.error("--paired requires a Triton run without --shadow")
        for backend in (("tilelang",) if args.compare_adam else ("tilelang", "ascendc")):
            register_experiment_backend(backend)
    if args.steps <= args.warmup:
        p.error("Expected at least one measured step")
    if args.output.exists() or int(os.environ["WORLD_SIZE"]) != 4:
        p.error("Expected four ranks and a fresh output path")
    root = Path(fsdp_turbo.__file__).resolve().parents[1]
    if args.sinkhorn:
        register_experiment_backend(args.sinkhorn_backend)
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    trainer = PTBTrainer(load_recipe(args, root), args)
    try:
        trainer.setup()
        opt = trainer.optimizer
        expected = "SinkhornMomentum" if args.sinkhorn else "ActiveRowAdam"
        if type(opt.sparse_optimizer).__name__ != expected or [t.layer_id for t in opt.tables] != [1, 4]:
            raise RuntimeError(f"Expected {expected} on layers 1 and 4")
        for t in opt.tables:
            if (t.local_rows != 12_001_280 // args.vp or t.mesh.size() != args.vp
                    or t._replica_size != 4 // args.vp):
                raise RuntimeError("Unexpected VP placement")
        spans = [initialize_table(t, args.checkpoint, layer, source_start=t.row_start) for t, layer in zip(opt.tables, (1, 14), strict=True)]
        initial = [digest(t.weight) for t in opt.tables]
        if args.timing:
            trainer.timer.anchor()
        trainer.train()
        validation = trainer.validate_ptb() if args.eval_ptb else None
        if args.timing:
            trainer.timer.anchor()
            trainer.timer.close(opt.sparse_optimizer)
            for record, timings in zip(trainer.records, trainer.timer.results()[args.warmup:], strict=True):
                record["markers"] = timings
        if args.sinkhorn:
            checks = []
            assert trainer.audit["used"]["sinkhorn_momentum"]["backend"] == args.sinkhorn_backend
            for table, before in zip(opt.tables, initial, strict=True):
                state = opt.sparse_optimizer.state[table.weight]
                after = digest(table.weight)
                assert state["step"] == args.steps and table.pending_sparse_grad() is None
                assert state["momentum"].dtype == torch.float32 and state["momentum"].device.type == "cpu"
                assert before != after and state["momentum"].isfinite().all()
                checks.append(dict(layer=table.layer_id, initial=before, final=after, steps=state["step"],
                                   momentum=digest(state["momentum"])))
                if "touched" in state:
                    checks[-1]["touched"] = int(state["touched"].sum())
        else:
            checks = check_tables(opt, initial, args.steps)
        if len(trainer.records) != args.steps - args.warmup or not all(
            math.isfinite(x[k]) for x in trainer.records for k in ("loss", "grad_norm")
        ):
            raise RuntimeError("Missing or nonfinite measurements")
        ranks = gather(dict(records=trainer.records, elapsed_ms=trainer.elapsed, allocated=trainer.allocated,
                            history=trainer.history, row_counts=trainer.row_counts,
                            calibration=trainer.timer.calibration if args.timing else None,
                            replay_checks=getattr(trainer, "replay_checks", []),
                            shadow_checks=getattr(trainer, "shadow_checks", []),
                            pairs=getattr(trainer, "pairs", []),
                            reserved=trainer.reserved, tables=checks, source_ranges=spans, audit=trainer.audit,
                            cpus=sorted(os.sched_getaffinity(0))))
        if args.vp == 2:
            for r in ranks:
                peers = [x for x in ranks if x["source_ranges"] == r["source_ranges"]]
                assert len(peers) == 2 and all(x["tables"] == r["tables"] for x in peers)
                assert all(x["row_counts"] == r["row_counts"] for x in peers)
        if not dist.get_rank():
            summary = None if args.shadow or args.paired or args.replay else summarize(dict(ranks=ranks), 0)
            source = root / "fsdp_turbo/models/deepseek/deepseek_v41/engram/sinkhorn_optimizer.py"
            report = dict(commit=commit, a5_yaml_sha256=args.yaml_hash, seed=args.seed, depth=6,
                          sinkhorn_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
                          layers=[1, 4], steps=args.steps, warmup=args.warmup, rows_per_rank=opt.tables[0].local_rows,
                          input_kind=args.input, input_sha256=trainer.input_sha256,
                          batch=args.batch, length=args.length, vp=args.vp, replicas=4 // args.vp,
                          cards=visible_devices(), device=torch.accelerator.get_device_name(), targets_per_step=4 * args.batch * args.length,
                          python=sys.version.split()[0], torch=torch.__version__, torch_npu=version("torch-npu"),
                          packages={k: version(k) for k in ("transformers", "triton-ascend", "cann-ops-transformer")},
                          train_sha256=hashlib.sha256((args.ptb / "ptb.train.txt").read_bytes()).hexdigest(),
                          attention_dim=args.attention_dim, rope_dim=args.rope_dim, window_size=args.window,
                          trainer="DeepseekV41Trainer", model=type(trainer.model).__name__,
                          hccl_expansion=os.getenv("HCCL_OP_EXPANSION_MODE", "default"),
                          hccl_algo=os.getenv("HCCL_ALGO", "default"),
                          optimizer=type(opt).__name__, sparse_optimizer=type(opt.sparse_optimizer).__name__,
                          ops=args.recipe["ops"], distributed=args.recipe["distributed"],
                          recipe=args.recipe["optimizer"], storage=args.recipe["model"]["engram_storage_backend"],
                          timing=args.timing, summary=summary, ranks=ranks, passed=True)
            if validation is not None:
                report["validation"] = validation
            if args.replay:
                report["passed"] = all(len(r["replay_checks"]) == args.steps * len(opt.tables) and
                                       all(not any(c["errors"].values()) for c in r["replay_checks"])
                                       for r in ranks)
        # Release mappings while the pinned tensors and their process groups
        # still exist. Nothing after train() contributes to the timing window.
        torch.accelerator.synchronize()
        dist.barrier()
        for table in opt.tables:
            for buffer in table._elastic_buffers.values():
                buffer.destroy()
            table._elastic_buffers.clear()
        dist.barrier()
        del opt, trainer
        gc.collect()
        torch.accelerator.synchronize()
        dist.barrier()
        if not dist.get_rank():
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
            print(summary, flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
