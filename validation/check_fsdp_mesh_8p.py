"""Check collective results at two message sizes before the eight-rank training run."""
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from fsdp_turbo.utils.device import set_accelerator_compatible


def main():
    backend = set_accelerator_compatible()
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(rank)
    dist.init_process_group(backend)
    try:
        device = torch.accelerator.current_accelerator()
        assert dist.get_world_size() == 8
        for size in (256, 16 * 1024 * 1024):
            part = torch.full((size,), rank + 1, device=device, dtype=torch.bfloat16)
            all_parts = torch.empty(8 * size, device=device, dtype=torch.bfloat16)
            dist.all_gather_into_tensor(all_parts, part)
            assert all_parts.view(8, size)[:, 0].tolist() == list(range(1, 9))
            dist.reduce_scatter_tensor(part, all_parts)
            assert (part == 8 * (rank + 1)).all().item()
        dist.barrier()
        if rank == 0:
            Path(sys.argv[1]).write_text(json.dumps(dict(passed=True, algo=os.environ["HCCL_ALGO"])) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
