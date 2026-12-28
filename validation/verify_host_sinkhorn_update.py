"""Exercise the host optimizer against dense DeepSeek TileLang calls, including restart."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import SinkhornMomentum
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible
from sinkhorn_update import update


def attach_shadow(opt):
    """Replay each clipped gradient via the original CPU packing and official TileLang kernels."""
    checks = []
    previous = {}

    @torch.no_grad()
    def compare(optimizer, args, kwargs):
        for table, grad in zip(opt.tables, kwargs["sparse_gradients"], strict=True):
            w = table.weight
            state = optimizer.state[w]
            ref, moment, seen = previous[w]
            if grad is not None:
                ids = grad.indices()[0]
                seen[ids] = True
            rows = seen.nonzero().flatten()
            g = torch.zeros((len(rows), 256), dtype=torch.bfloat16)
            if grad is not None:
                g.index_copy_(0, torch.searchsorted(rows, ids), grad.values().bfloat16())
            device = torch.accelerator.current_accelerator()
            packed = ref[rows].to(torch.float8_e4m3fn).to(device)
            m = moment[rows].to(device)
            mask = update(packed, m, g.to(device), backend="official", group=table.mesh.get_group(),
                          global_rows=table.logical_num_embeddings, weight_step=optimizer.param_groups[0]["lr"]).cpu()
            moment[rows] = m.cpu()
            ref[rows[mask]] = packed.cpu().bfloat16()[mask]
            assert torch.equal(seen, state["touched"])
            assert torch.equal(ref[rows].view(torch.int16), w[rows].view(torch.int16))
            assert torch.equal(moment[rows].view(torch.int32), state["momentum"][rows].view(torch.int32))
            checks.append([state["step"], table.layer_id, len(rows), int(mask.sum())])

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
    args = parser.parse_args()
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(0)
    dist.init_process_group(backend)
    try:
        torch.manual_seed(42)
        set_ops_backend_config({"sinkhorn_momentum": "ascendc"})
        device = torch.accelerator.current_accelerator()
        mesh = SimpleNamespace(device_type=device.type, get_group=lambda: dist.group.WORLD)
        results = []
        for pinned in (False, True):
            shape = (4097, 256)
            ref = torch.randn(shape).mul_(0.02).bfloat16()
            param = torch.nn.Parameter(ref.pin_memory() if pinned else ref.clone())
            momentum = torch.zeros(shape, device=device)
            table = SimpleNamespace(embedding_dim=256, mesh=mesh, weight=param, logical_num_embeddings=len(ref))
            opt = SinkhornMomentum([table], lr=0.0003)
            for step, count in enumerate([0, 17, 1023, 0, 4097, 0], 1):
                grad = torch.zeros(shape)
                if count:
                    grad[:count] = torch.randn(count, 256)
                    grad[0] *= 1e-10
                sparse = grad.to_sparse(1).coalesce() if count else None
                w = ref.to(torch.float8_e4m3fn).to(device)
                mask = update(w, momentum, grad.bfloat16().to(device), backend="official",
                              weight_step=0.0003, global_rows=len(ref)).cpu()
                ref[mask] = w.cpu().bfloat16()[mask]
                opt.step(sparse_gradients=[sparse])
                state = opt.state[param]
                assert state["step"] == step
                assert torch.equal(state["momentum"].view(torch.int32), momentum.cpu().view(torch.int32))
                assert torch.equal(param.view(torch.int16), ref.view(torch.int16))
                assert not mask[0] and (step == 1 or mask.any())
                results.append(dict(pinned=pinned, step=step, input_rows=count, selected=int(mask.sum()),
                                    weight_mismatches=0, momentum_mismatches=0))
                if step == 3:
                    saved = copy.deepcopy(opt.state_dict())
                    opt = SinkhornMomentum([table], lr=0.0003)
                    opt.load_state_dict(saved)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
