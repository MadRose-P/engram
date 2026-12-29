"""Deterministic CPU loss probe. This is not the four-card trainer benchmark."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import ActiveRowAdam
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import TorchHostOffloadEngram
from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import SinkhornMomentum
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum


@torch.no_grad()
def full_step(table, moment, grad, *, freeze_absent):
    rows = grad.indices()[0]
    work = moment
    if freeze_absent:
        work = torch.zeros_like(moment)
        work[rows] = moment[rows]
    w = table.weight.to(torch.float8_e4m3fn)
    keep = sinkhorn_momentum(w, work, grad.to_dense().bfloat16(), 0.0003, table.logical_num_embeddings)
    table.weight[keep] = w.bfloat16()[keep]
    if freeze_absent:
        moment[rows] = work[rows]


class Head(torch.nn.Linear):
    def clip_grad_norm_(self, max_norm, norm_type):
        return torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm, norm_type)


def train(mesh, rule):
    torch.manual_seed(1541)
    table = TorchHostOffloadEngram(2048, 256, layer_id=1, pin_memory=False)
    table.shard_(mesh)
    head = Head(256, 64, bias=False)
    dense = torch.optim.AdamW(head.parameters(), lr=0.0003)
    moment = torch.zeros_like(table.weight, dtype=torch.float32)
    if rule == "sparse":
        opt = SinkhornMomentum([table], lr=0.0003)
    elif rule == "adam":
        opt = ActiveRowAdam([table.weight], lr=0.0003)
    history = []
    for _ in range(180):
        ids = torch.randint(2048, (64,))
        labels = ids.remainder(64)
        loss = torch.nn.functional.cross_entropy(head(table(ids).float() * 16), labels)
        loss.backward()
        norm = table.custom_clip_grad_norm(head, [table], 1.0, 2.0, dist.group.WORLD)
        dense.step()
        dense.zero_grad(set_to_none=True)
        grad = table.pending_sparse_grad()
        if rule in ("sparse", "adam"):
            opt.step(sparse_gradients=[grad])
            if rule == "sparse":
                moment = opt.state[table.weight]["momentum"]
        else:
            full_step(table, moment, grad, freeze_absent=rule == "masked")
        table.mark_sparse_step_complete()
        history.append((loss.item(), norm, grad._nnz()))
    return history, table.weight.detach(), moment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 1
        mesh = init_device_mesh("cpu", (1,))
        base, w, m = train(mesh, "sparse")
        report = {"sparse": base}
        for rule in ("masked", "history", "adam"):
            trial, other_w, other_m = train(mesh, rule)
            report[rule] = trial
            diff = [abs(a[0] - b[0]) for a, b in zip(base, trial, strict=True)]
            if rule == "masked":
                assert trial == base and torch.equal(w, other_w) and torch.equal(m, other_m)
            print(rule, "mean/max loss delta", mean(diff), max(diff))
        args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
