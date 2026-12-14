"""Paired DeepSeek-V4.1 loss and Engram-state comparison, using local FSDPTurbo on PYTHONPATH."""

import argparse
from contextlib import ExitStack
import csv
import math
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from fsdp_turbo.models.deepseek.deepseek_v41.adapter import (
    _build_deepseek_v41_model, initialize_deepseek_v41_model,
)
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs
from fsdp_turbo.ops.engram_sinkhorn import (
    SinkhornDDRWorkspace, SinkhornRecipe, sinkhorn_reference, sinkhorn_step_,
)

FP8 = torch.float8_e4m3fn
ROWS = 2048
LOCAL_ROWS = ROWS // 2
WIDTH = 256
VOCAB = 64


def build(mesh, seed, *, layers=2, engram_layers=(1,), dim=32, sequence_length=16,
          hash_vocab=479):
    torch.manual_seed(seed)
    vocab = {f"word{i}": i for i in range(VOCAB)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab)))
    args = ModelArgs(max_batch_size=2, max_seq_len=sequence_length, vocab_size=VOCAB, dim=dim,
                     moe_inter_dim=dim, n_layers=layers, n_mtp_layers=0, n_heads=2,
                     n_routed_experts=4, n_activated_experts=2, q_lora_rank=32,
                     head_dim=32, rope_head_dim=16, o_groups=1, o_lora_rank=32,
                     window_size=sequence_length, compress_ratios=(0,) * layers, kv_source_layers=(),
                     index_source_layers=(), original_seq_len=0,
                     engram_layer_ids=engram_layers, engram_max_ngram_size=3,
                     engram_num_embeddings=(ROWS,) * len(engram_layers), engram_vocab_size=hash_vocab,
                     engram_n_heads=2, engram_head_dim=WIDTH,
                     engram_compressed_vocab_size=VOCAB)
    model = _build_deepseek_v41_model(args, tokenizer=tokenizer)
    table = model.model.layers[1].engram.embed
    table.pin_memory = False
    if mesh is not None:
        table.shard_(mesh)
    initialize_deepseek_v41_model(model)
    backbone = [p for p in model.parameters() if p is not table.weight]
    optimizer = torch.optim.AdamW(backbone, lr=0.001, weight_decay=0.0, foreach=False)
    return model, table, optimizer


class Trajectory:
    def __init__(self, mesh, seed, backend, workspace, group, state_dtype=FP8):
        self.group = group
        self.reference_step = sinkhorn_reference
        self.direction = None
        self.model, self.table, self.optimizer = build(mesh, seed)
        self.backend = backend
        self.workspace = workspace
        self.state_dtype = state_dtype
        self.weight = self.table.weight.detach().to(FP8).to(state_dtype)
        self.momentum = torch.zeros_like(self.weight, dtype=torch.float32)
        if backend == "ddr":
            self.weight = self.weight.pin_memory()
            self.momentum = self.momentum.pin_memory()
        self.sync_lookup()

    @torch.no_grad()
    def sync_lookup(self):
        self.table.weight.copy_(self.weight.float())

    @torch.no_grad()
    def evaluate(self, ids):
        self.model.eval()
        return self.model(input_ids=ids, labels=ids).loss.item()

    def step(self, ids, recipe):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.table.clear_sparse_gradient()
        loss = self.model(input_ids=ids, labels=ids).loss
        loss.backward()
        # Host fetch backward sums requester contributions on each row owner.
        gradient = self.table.pending_sparse_grad().to_dense().div_(dist.get_world_size())
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    dist.all_reduce(param.grad)
                    param.grad.div_(dist.get_world_size())
        assert torch.isfinite(gradient).all() and torch.isfinite(loss)
        grad = gradient.clamp(-448, 448).to(FP8) if self.state_dtype == FP8 else gradient.to(self.state_dtype)
        before = self.weight.view(torch.uint8).clone()
        if self.backend == "reference":
            def gather(tensor):
                shards = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
                dist.all_gather(shards, tensor)
                return torch.cat(shards)
            result = self.reference_step(
                gather(self.weight.view(torch.uint8)).view(self.state_dtype), gather(self.momentum),
                gather(grad.view(torch.uint8)).view(self.state_dtype), recipe)
            full_weight, full_momentum, full_keep = result[:3]
            rank = dist.get_rank()
            if len(result) == 4:
                self.direction = result[3].chunk(2)[rank]
            self.weight = full_weight.chunk(2)[rank].clone()
            self.momentum = full_momentum.chunk(2)[rank].clone()
            keep = full_keep.chunk(2)[rank]
        elif self.backend == "eager":
            keep = sinkhorn_step_(self.weight, self.momentum, grad, recipe,
                                  shard_group=self.group, chunk_rows=73)
        else:
            grad = grad.pin_memory()
            keep = self.workspace.step_(self.weight, self.momentum, grad, recipe, shard_group=self.group)
        self.sync_lookup()
        self.optimizer.step()
        changed = (before != self.weight.view(torch.uint8)).sum().item()
        return loss.item(), gradient, grad, keep, changed


def batch(generator, sequence_length=16):
    # Predict the next token in synthetic cyclic sequences from independently sampled starts.
    starts = torch.randint(VOCAB, (2, 1), generator=generator)
    strides = torch.randint(1, 6, (2, 1), generator=generator)
    return (starts + strides * torch.arange(sequence_length)) % VOCAB


def run(args, stack):
    assert dist.get_world_size() == 2
    rank = dist.get_rank()
    mesh = dist.device_mesh.DeviceMesh("cpu", [0, 1])
    group = dist.group.WORLD
    workspace = None
    if args.backend == "ddr":
        from fsdp_turbo.utils.device import set_accelerator_compatible
        assert set_accelerator_compatible() == "hccl"
        torch.accelerator.set_device(rank)
        group = dist.new_group(backend="hccl")
        stack.callback(dist.destroy_process_group, group)
        workspace = stack.enter_context(SinkhornDDRWorkspace(
            LOCAL_ROWS, torch.device("npu", rank), chunk_rows=128, cpu_threads=1))
    a = Trajectory(mesh, args.seed, "reference", None, dist.group.WORLD,
                   FP8 if args.reference_dtype == "fp8" else torch.bfloat16)
    if args.reference != "local":
        from functools import partial
        from deepseek_sinkhorn_reference import deepseek_step

        if args.reference == "deepseek-npu" and args.backend != "ddr":
            raise ValueError("deepseek-npu requires the leased DDR run")
        device = torch.device("npu", rank) if args.reference == "deepseek-npu" else torch.device("cpu")
        a.reference_step = partial(deepseek_step, device=device, return_direction=args.backend == "ddr")
    b = Trajectory(mesh, args.seed, args.backend, workspace, group)
    train_rng = torch.Generator().manual_seed(8451 + rank)
    validation = batch(torch.Generator().manual_seed(195 + rank))
    initial = [v.evaluate(validation) for v in (a, b)]
    print(f"initial_eval={initial} physical_shape={list(a.weight.shape)}", flush=True)
    assert initial[0] == initial[1]
    recipe = SinkhornRecipe()
    mismatched_steps = 0
    within_tolerance = True
    with args.csv.with_name(f"{args.csv.stem}-rank{rank}{args.csv.suffix}").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("step", "train_reference", "train_candidate", "eval_reference", "eval_candidate",
                         "weight_diff_bytes", "momentum_max_abs", "mask_diff_rows", "changed_bytes",
                         "kept_rows", "raw_grad_nonzero", "fp8_grad_nonzero", "grad_diff_elements", "weight_max_abs",
                         "direction_max_abs", "direction_relative_l2"))
        for step in range(1, args.steps + 1):
            ids = batch(train_rng)
            la, _, qa, ma, _ = a.step(ids, recipe)
            lb, gb, qb, mb, changed = b.step(ids, recipe)
            va, vb = a.evaluate(validation), b.evaluate(validation)
            same_dtype = a.weight.dtype == b.weight.dtype
            wd = (a.weight.view(torch.uint8) != b.weight.view(torch.uint8)).sum().item() if same_dtype else None
            weight_max_abs = (a.weight.float() - b.weight.float()).abs().max().item()
            md = (a.momentum - b.momentum).abs().max().item()
            kd = (ma != mb).sum().item()
            gd = (qa.float() != qb.float()).sum().item()
            direction_max_abs = direction_relative_l2 = None
            if a.direction is not None:
                # The pinned DDR implementation leaves the final normalized rows in this buffer.
                candidate = workspace._direction[:LOCAL_ROWS].cpu() * math.sqrt(WIDTH)
                difference = candidate - a.direction
                direction_max_abs = difference.abs().max().item()
                direction_relative_l2 = (difference.norm() / a.direction.norm().clamp_min(1e-30)).item()
                if same_dtype:
                    torch.testing.assert_close(candidate, a.direction, rtol=1e-5, atol=1e-5)
            writer.writerow((step, la, lb, va, vb, wd, md, kd, changed, mb.sum().item(),
                             gb.count_nonzero().item(), qb.float().count_nonzero().item(), gd, weight_max_abs,
                             direction_max_abs, direction_relative_l2))
            out.flush()
            if same_dtype and (wd or md or kd or gd or la != lb or va != vb):
                mismatched_steps += 1
            if same_dtype and args.reference != "local":
                # Require identical discrete outputs and losses, and a bounded FP32 momentum error.
                within_tolerance &= (wd == kd == gd == 0 and la == lb and va == vb and
                                     torch.allclose(a.momentum, b.momentum, rtol=2e-6, atol=2e-6))
            assert torch.isfinite(torch.tensor([la, lb, va, vb, md])).all()
    if args.reference_dtype == "fp8":
        if args.reference == "local":
            assert mismatched_steps == 0
        else:
            assert within_tolerance
        print(f"passed {args.steps} paired steps; steps with any bitwise difference={mismatched_steps}", flush=True)
    else:
        print(f"completed {args.steps} paired steps with different storage dtypes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("eager", "ddr"), default="eager")
    parser.add_argument("--reference", choices=("local", "deepseek-cpu", "deepseek-npu"), default="local")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--reference-dtype", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--seed", type=int, default=1541)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        dist.init_process_group("gloo")
        stack.callback(dist.destroy_process_group)
        run(args, stack)
