"""Collect one MindStudio PipeTimeline per Sinkhorn kernel on one leased NPU."""
import argparse
from pathlib import Path
import subprocess
import sys


KERNELS = (
    "engram_sinkhorn_momentum_kernel_asc_kernel",
    "momentum_norm_kernel",
    "engram_sinkhorn_step_kernel_asc_kernel",
    "recompute_step_kernel_kernel",
    "engram_sinkhorn_step_reduce_kernel_asc_kernel",
    "engram_sinkhorn_finalize_kernel_asc_kernel",
    "writeback_kernel",
)


def launch(detail, rows):
    import torch
    import torch_npu
    from tile_kernels.config import get_num_vec_cores, set_num_sms
    from tile_kernels.engram import (
        engram_sinkhorn_finalize, engram_sinkhorn_momentum_update,
        engram_sinkhorn_step, engram_sinkhorn_step_reduce,
    )
    from sinkhorn_tilelang_recompute import (
        get_momentum_norm_kernel, get_recompute_step_kernel, get_writeback_kernel,
    )
    from sinkhorn_tilelang_update import RECIPE, WEIGHT_STEP, WIDTH

    torch.npu.set_device(0)
    if detail:
        # Limit the number of instrumented sub-blocks and the trace per core.
        set_num_sms(4)
    cores = get_num_vec_cores()
    beta, _, eps, _ = RECIPE
    shape = (rows, WIDTH)
    torch.manual_seed(1541)
    g = torch.randn(shape, dtype=torch.bfloat16).npu()
    m = torch.zeros(shape, device="npu")
    m2 = m.clone()
    w = torch.zeros(shape, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    r = torch.ones(shape[0], device="npu")
    r2 = r.clone()
    c = torch.ones(WIDTH, device="npu")
    norms = torch.empty_like(r)
    sums = torch.empty_like(c)
    parts = torch.empty((cores, WIDTH), device="npu")
    base = engram_sinkhorn_momentum_update(g.flatten(), m.flatten(), beta).view(shape)
    _, partial = engram_sinkhorn_step(base, r, c, eps)
    engram_sinkhorn_step_reduce(partial, sums)
    engram_sinkhorn_finalize(base, r, c, eps, WIDTH**.5)
    get_momentum_norm_kernel(WIDTH, beta, cores)(g, m2, norms)
    get_recompute_step_kernel(WIDTH, eps, beta, cores)(g, m2, r2, c, norms, parts)
    get_writeback_kernel(WIDTH, eps, beta, cores)(g, m2, w, r2, c, -WEIGHT_STEP)
    torch.npu.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--launch", action="store_true")
    p.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    p.add_argument("--detail", action="store_true", help="Use 512 rows and 8 vector cores to reduce trace loss")
    p.add_argument("--rows", type=int, help="Override rows per shard, in multiples of 16")
    p.add_argument("--warm-up", type=int, default=5, help="msprof op warm-up launches")
    args = p.parse_args()
    if args.rows is None:
        args.rows = 512 if args.detail else 32768
    if args.rows <= 0 or args.rows % 16:
        p.error("--rows must be a positive multiple of 16")
    if args.launch:
        launch(args.detail, args.rows)
        return
    failed = []
    for kernel in args.kernels:
        folder = args.output.resolve() / kernel
        folder.mkdir(parents=True, exist_ok=False)
        print(kernel, flush=True)
        with (folder / "run.log").open("w") as log:
            result = subprocess.run([
                "msprof", "op", "--aic-metrics=PipeTimeline", "--kernel-name=" + kernel,
                "--warm-up=" + str(args.warm_up),
                "--output=" + str(folder), sys.executable, str(Path(__file__).resolve()), "--launch",
                "--rows", str(args.rows),
                *(["--detail"] if args.detail else []),
            ], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not any(f.stat().st_size for f in folder.rglob("visualize_data.bin")):
            failed.append(kernel)
    if failed:
        raise RuntimeError(f"Check run.log for {failed}")


if __name__ == "__main__":
    main()
