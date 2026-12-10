"""Compose DeepSeek's pinned, pure PyTorch Engram functions on one complete table."""

import ast
import functools
import hashlib
import math
import os
from pathlib import Path

import torch

# https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18
HASHES = {
    "config.py": "d081ab35dec0d1e949425405ffbacb9ca4797bc07062011f664a64ef7f03920f",
    "torch/engram.py": "1a82dcdbdaec0b2e96a7ee2de03fc63f1323d65a36d6efa626ddc1a564a699d0",
}


@functools.cache
def load_official_functions():
    """Load unchanged function definitions without importing TileLang's JIT runtime."""
    root = Path(os.environ.get("TILEKERNELS_ROOT", Path(__file__).resolve().parents[1] / "ref/TileKernels"))
    namespace = {"torch": torch, "functools": functools, "os": os}
    for filename, digest in HASHES.items():
        path = root / "tile_kernels" / filename
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Unexpected TileKernels version at {path}")
        tree = ast.parse(source)
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                     and (f.name == "is_ascend" or f.name.startswith("engram_sinkhorn_"))]
        exec(compile(tree, str(path), "exec"), namespace)
    return (namespace["engram_sinkhorn_momentum_update_ref"], namespace["engram_sinkhorn_step_ref"],
            namespace["engram_sinkhorn_finalize_ref"])


@torch.no_grad()
def deepseek_step(weight, momentum, gradient, recipe, *, device, return_direction=False):
    """Official momentum/row step/finalize, with local orchestration and dtype writeback."""
    prepare, row_step, finish = load_official_functions()
    m = momentum.to(device=device, dtype=torch.float32, copy=True)
    grad = gradient.float().to(device)
    direction = prepare(grad.flatten(), m.flatten(), recipe.beta).view_as(m)
    lengths = torch.linalg.vector_norm(direction, dim=1)
    keep = lengths > recipe.tau * lengths.mean()
    base = torch.where(keep[:, None], direction, 0.0)
    active_cols = (base != 0).any(dim=0)
    rows = keep.float()
    cols = torch.ones(weight.shape[1], device=device, dtype=torch.float32)
    col_energy = torch.empty_like(cols)
    for _ in range(recipe.iterations // 2):
        row_step(base, rows, cols, col_energy, recipe.eps)
        # A zero column stays zero under direct normalization. Keep its cumulative
        # scale finite even when repeated division by a tiny epsilon would overflow.
        cols = torch.where(active_cols, cols / (col_energy.sqrt() + recipe.eps), 0.0)
    update = finish(base, rows, cols, recipe.eps, math.sqrt(weight.shape[1]))
    if not torch.isfinite(update).all():
        raise ArithmeticError("Nonfinite update in the composed reference")
    # Explicit project FP8 writeback on CPU after the official functions.
    update = update.cpu()
    new_weight = weight.float() - (recipe.lr * recipe.gamma) * update
    if weight.dtype == torch.float8_e4m3fn:
        new_weight.clamp_(-448, 448)
    result = new_weight.to(weight.dtype), m.cpu(), keep.cpu()
    if return_direction:
        return (*result, update)
    return result
