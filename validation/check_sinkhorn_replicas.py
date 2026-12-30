"""Exercise native host-table replica synchronization and clipping on four CPU processes."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import TorchHostOffloadEngram
from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import SinkhornMomentum
from fsdp_turbo.ops.registry import set_ops_backend_config
from verify_sparse_loss_cpu import Head


def run(vp, ids, values):
    mesh = init_device_mesh("cpu", (4 // vp, vp), mesh_dim_names=("replica", "vp"))
    table = TorchHostOffloadEngram(4096, 256, layer_id=1, pin_memory=False)
    table.shard_(mesh["vp"])
    table.wire_replica_mesh(mesh["replica"])
    table.weight.data.zero_()
    opt = SinkhornMomentum([table], lr=3.e-4)
    head = Head(2, 1, bias=False)
    steps = []
    for queries, gradients in zip(ids, values):
        head.weight.grad = torch.tensor([[0.25, 0.5]])
        table(queries).float().backward(gradients)
        norm = table.custom_clip_grad_norm(head, [table], 1.0, 2.0, dist.group.WORLD)
        sparse = table.pending_sparse_grad()
        opt.step(sparse_gradients=[sparse])
        steps.append((norm, sparse._nnz()))
        table.mark_sparse_step_complete()
    return (steps, table.weight.detach(), opt.state[table.weight]["momentum"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 4
        set_ops_backend_config({"sinkhorn_momentum": "eager"})
        rng = torch.Generator().manual_seed(1541 + dist.get_rank())
        ids = torch.randint(4096, (12, 1024), generator=rng)
        ids[:, :4] = torch.tensor([0, 1024, 2048, 3072])
        values = torch.randint(-2, 3, (*ids.shape, 256), generator=rng).float()
        a, b = [run(v, ids, values) for v in (4, 2)]
        for data in (a, b):
            group = [None] * 4
            dist.all_gather_object(group, data[0])
            if data is a:
                base = group
            else:
                assert group[0] == group[2] and group[1] == group[3]
                for i in range(len(ids)):
                    assert sum(r[i][1] for r in base) == sum(r[i][1] for r in group[:2])
                    torch.testing.assert_close(group[0][i][0], base[0][i][0], rtol=2e-6, atol=0.)
        results = dict(steps=len(ids), rows_vp4=[sum(r[i][1] for r in base) for i in range(len(ids))],
                       rows_vp2=[sum(r[i][1] for r in group) for i in range(len(ids))])
        for key, x, y in zip(("weight", "momentum"), a[1:], b[1:]):
            shards = [torch.empty_like(y) for _ in range(4)]
            dist.all_gather(shards, y)
            assert all(torch.equal(shards[i], shards[i + 2]) for i in range(2))
            original = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(original, x)
            delta = (torch.cat(original).float() - torch.cat(shards[:2]).float()).abs()
            results[key] = dict(different=int(delta.count_nonzero()), max_abs=float(delta.max()))
        if not dist.get_rank():
            print(results, flush=True)
            args.output.write_text(json.dumps(results) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
