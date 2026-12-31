"""Check sparse row updates against DeepSeek TileLang, including absent rows and restart."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import SinkhornMomentum
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum
import fsdp_ascendc  # noqa: F401
from fsdp_turbo.utils.device import set_accelerator_compatible
from sinkhorn_update import update


def attach_replay(opt):
    """Compare actual device outputs and CPU writes with a replay of the same packed inputs."""
    import fsdp_deepseek
    from fsdp_turbo.models.deepseek.deepseek_v41.engram import sinkhorn_optimizer

    checks, pending = [], []
    live = sinkhorn_optimizer.sinkhorn_momentum

    def digest(tensor):
        data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        return hashlib.sha256(memoryview(data)).hexdigest()

    def different_rows(left, right):
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[left.element_size()]
        return int((left.view(bits) != right.view(bits)).any(dim=1).sum())

    def replay(w, m, g, lr, global_rows, group):
        if not checks:
            before[len(pending)][2]["packed_grad"] = digest(g)
        ref_w = w.view(torch.uint8).clone().view(w.dtype)
        ref_m = m.clone()
        ref_keep = fsdp_deepseek.deepseek(ref_w, ref_m, g, lr, global_rows, group)
        keep = live(w, m, g, lr, global_rows, group)
        errors = dict(mask=int((ref_keep != keep).sum()), fp8=different_rows(ref_w, w),
                      fp32=different_rows(ref_m, m))
        pending.append((ref_keep.cpu(), ref_w.bfloat16().cpu(), ref_m.cpu(), errors))
        return keep

    def begin(optimizer, args, kwargs):
        for table, grad in zip(optimizer.tables, kwargs["sparse_gradients"], strict=True):
            coalesced = grad.coalesce()
            rows = coalesced.indices()[0]
            old = table.weight.detach()[rows]
            inputs = {}
            if not checks:
                inputs = dict(rows=digest(rows), weight=digest(old), grad=digest(coalesced.values()))
            before.append((rows, old, inputs))
        sinkhorn_optimizer.sinkhorn_momentum = replay

    def compare(optimizer, args, kwargs):
        sinkhorn_optimizer.sinkhorn_momentum = live
        for table, (rows, old, inputs), (keep, new, moment, errors) in zip(optimizer.tables, before, pending, strict=True):
            state = optimizer.state[table.weight]
            expected = torch.where(keep[:, None], new, old)
            errors.update(host_w=different_rows(expected, table.weight.detach()[rows]),
                          host_m=different_rows(moment, state["momentum"][rows]))
            checks.append(dict(step=state["step"], layer=table.layer_id, rows=len(rows),
                               kept=int(keep.sum()), errors=errors))
            if inputs:
                checks[-1]["first_inputs"] = inputs
        pending.clear()
        before.clear()

    before = []
    opt.sparse_optimizer.register_step_pre_hook(begin)
    opt.sparse_optimizer.register_step_post_hook(compare)
    return checks


def attach_shadow(opt):
    """Use official kernels on present rows and check previously visited rows stay frozen."""
    checks = []
    previous = {}

    @torch.no_grad()
    def compare(optimizer, args, kwargs):
        for table, grad in zip(opt.tables, kwargs["sparse_gradients"], strict=True):
            w = table.weight
            ref, moment, seen = previous[w]
            rows = grad.indices()[0] if grad is not None else torch.empty(0, dtype=torch.long)
            g = grad.values().bfloat16() if grad is not None else torch.empty((0, 256), dtype=torch.bfloat16)
            seen[rows] = True
            device = torch.accelerator.current_accelerator()
            packed = ref[rows].to(torch.float8_e4m3fn).to(device)
            m = moment[rows].to(device)
            mask = update(packed, m, g.to(device), backend="official", group=table.mesh.get_group(),
                          global_rows=table.logical_num_embeddings, weight_step=optimizer.param_groups[0]["lr"]).cpu()
            moment[rows] = m.cpu()
            ref[rows[mask]] = packed.cpu().bfloat16()[mask]
            state = optimizer.state[w]
            visited = seen.nonzero().flatten()
            assert torch.equal(ref[visited].view(torch.int16), w[visited].view(torch.int16))
            if len(visited):
                assert torch.equal(moment[visited].view(torch.int32), state["momentum"][visited].view(torch.int32))
            checks.append([state.get("step", 0), table.layer_id, len(rows), int(mask.sum()), len(visited),
                           int((g == 0).all(dim=1).sum())])

    def begin(optimizer, args, kwargs):
        if not previous:
            for table in opt.tables:
                w = table.weight
                previous[w] = (w.detach().clone(), torch.zeros_like(w, dtype=torch.float32),
                               torch.zeros(len(w), dtype=torch.bool))

    opt.sparse_optimizer.register_step_pre_hook(begin)
    opt.sparse_optimizer.register_step_post_hook(compare)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("triton", "ascendc"), default="ascendc")
    parser.add_argument("--cpu", action="store_true", help="Use Gloo and the eager reference without an NPU")
    args = parser.parse_args()
    backend = "gloo" if args.cpu else set_accelerator_compatible()
    if not args.cpu:
        torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.manual_seed(42 + rank)
        set_ops_backend_config({"sinkhorn_momentum": "eager" if args.cpu else args.backend})
        device = torch.device("cpu") if args.cpu else torch.accelerator.current_accelerator()
        mesh = SimpleNamespace(device_type=device.type, get_group=lambda: dist.group.WORLD)
        results = []
        for pinned in ([False] if args.cpu else [False, True]):
            shape = (4097, 256)
            ref = torch.randn(shape).mul_(0.02).bfloat16()
            param = torch.nn.Parameter(ref.pin_memory() if pinned else ref.clone())
            momentum = torch.zeros(shape)
            table = SimpleNamespace(embedding_dim=256, mesh=mesh, weight=param, logical_num_embeddings=len(ref) * world)
            opt = SinkhornMomentum([table], lr=0.0003)
            updates = 0
            for step, count in enumerate([17, 1023, 2, 0, 4097, 0], 1):
                # Only rank 0 lacks a gradient in step 2. Step 3 revisits a row with an explicit
                # zero from two cancelling contributions; step 4 has an empty COO everywhere.
                ids = torch.arange(count)
                values = torch.randn(count, 256)
                if step == 3:
                    ids = torch.tensor([16, 16])
                    values[1] = -values[0]
                elif count:
                    values[0] *= 1e-10
                sparse = torch.sparse_coo_tensor(ids[None], values, shape)
                if (step == 2 and rank == 0) or step == 6:
                    sparse = None
                rows = torch.unique(ids) if sparse is not None else ids[:0]
                grad = torch.zeros(shape)
                if sparse is not None:
                    grad.index_add_(0, ids, values)
                    updates += 1
                # Independent dense reference: absent rows contribute neither G nor old M to A.
                # Their original M survives in CPU storage, including across a restart.
                active_m = torch.zeros_like(momentum)
                active_m[rows] = momentum[rows]
                m = active_m.to(device)
                w = ref.to(torch.float8_e4m3fn).to(device)
                if args.cpu:
                    mask = sinkhorn_momentum(w, m, grad.bfloat16(), 0.0003,
                                             table.logical_num_embeddings, dist.group.WORLD)
                else:
                    mask = update(w, m, grad.bfloat16().to(device), backend="official",
                                  weight_step=0.0003, global_rows=table.logical_num_embeddings).cpu()
                momentum[rows] = m.cpu()[rows]
                ref[mask] = w.cpu().bfloat16()[mask]
                opt.step(sparse_gradients=[sparse])
                state = opt.state[param]
                assert state["step"] == updates
                assert torch.equal(state["momentum"].view(torch.int32), momentum.view(torch.int32))
                assert torch.equal(param.view(torch.int16), ref.view(torch.int16))
                assert not mask[0] and int(mask.sum()) == len(rows) - int(0 in rows)
                results.append(dict(rank=rank, pinned=pinned, step=step, input_rows=len(rows),
                                    missing=sparse is None, selected=int(mask.sum()),
                                    weight_mismatches=0, momentum_mismatches=0))
                if step == 2:
                    saved = copy.deepcopy(opt.state_dict())
                    opt = SinkhornMomentum([table], lr=0.0003)
                    opt.load_state_dict(saved)
        reports = [None] * world
        dist.all_gather_object(reports, results)
        if rank == 0:
            args.output.write_text(json.dumps(reports, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
