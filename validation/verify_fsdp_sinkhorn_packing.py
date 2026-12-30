"""Compare the registered packed optimizer with the original dense Ascend C call."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.ops.sinkhorn_momentum import sinkhorn_momentum
import fsdp_ascendc  # noqa: F401
from sinkhorn_update import update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    backend = set_accelerator_compatible()
    torch.accelerator.set_device_index(0)
    dist.init_process_group(backend)
    try:
        torch.manual_seed(1541)
        set_ops_backend_config({"sinkhorn_momentum": "ascendc"})
        results = []
        for rows, hits, history in [(257, 0, 0), (1025, 0, 17), (2049, 159, 80), (65539, 86, 3117),
                                    (1901, 1901, 0)]:
            idx = torch.randperm(rows)
            packed = idx[:hits + history].sort().values
            w = (torch.randn(rows, 256) * 0.02).to(torch.float8_e4m3fn)
            g = torch.zeros_like(w, dtype=torch.bfloat16)
            g[idx[:hits]] = torch.randn(hits, 256).bfloat16()
            m = torch.zeros_like(w, dtype=torch.float32)
            m[idx[hits:hits+history]] = torch.randn(history, 256) * 0.05
            device = torch.accelerator.current_accelerator()
            wf, mf, gf = w.to(device), m.to(device), g.to(device)
            wp = w.view(torch.uint8)[packed].view(w.dtype).to(device)
            mp = m[packed].to(device)
            step = 0.0003
            selected = sinkhorn_momentum(wp, mp, g[packed].to(device), step, rows, dist.group.WORLD)
            mask = update(wf, mf, gf, backend="ascendc", global_rows=rows, weight_step=step)
            expanded = torch.zeros(rows, dtype=torch.bool)
            expanded[packed] = selected.cpu()
            assert torch.equal(mask.cpu(), expanded)
            m[packed] = mp.cpu()
            assert torch.equal(mf.cpu(), m)
            result = w.view(torch.uint8).clone()
            result[packed] = wp.cpu().view(torch.uint8)
            diff = int((wf.cpu().view(torch.uint8) != result).sum())
            assert diff == 0, diff
            results.append(dict(rows=rows, hits=hits, history=history, selected=int(expanded.sum()),
                                changed=int((result != w.view(torch.uint8)).sum()), mismatched=diff))
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
