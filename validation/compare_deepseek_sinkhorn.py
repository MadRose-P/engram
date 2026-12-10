"""Compare unchanged DeepSeek PyTorch functions with FSDPTurbo's CPU or leased NPU paths."""

import argparse
from contextlib import nullcontext
import csv
import math
from pathlib import Path

import torch

from deepseek_sinkhorn_reference import deepseek_step
from fsdp_turbo.ops.engram_sinkhorn import SinkhornDDRWorkspace, SinkhornRecipe, sinkhorn_step_


@torch.no_grad()
def compare(args):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if args.device == "npu":
        from fsdp_turbo.utils.device import set_accelerator_compatible
        assert set_accelerator_compatible() == "hccl"
        torch.accelerator.set_device(0)
        device = torch.device("npu:0")
    generator = torch.Generator().manual_seed(1541)
    recipes = {
        "colleague": SinkhornRecipe(),
        "paper": SinkhornRecipe(beta=0.95, tau=0.001, eps=1e-20, iterations=11),
        "visible_epsilon": SinkhornRecipe(beta=0.9, tau=0.1, eps=0.025, iterations=5),
    }
    records = []
    for width in (168, 256, 768):
        for dtype in (torch.float32, torch.bfloat16, torch.float8_e4m3fn):
            for profile in ("dense", "sparse", "zero"):
                for recipe_name, recipe in recipes.items():
                    # DDR's public contract fixes beta=0.9 and width=256.
                    use_ddr = args.device == "npu" and width == 256 and dtype == torch.float8_e4m3fn
                    if use_ddr and recipe.beta != 0.9:
                        continue
                    rows, padding = 37, 2
                    weight = (0.02 * torch.randn(rows + padding, width, generator=generator)).to(dtype)
                    momentum = torch.randn(rows + padding, width, generator=generator) * 0.01
                    if profile != "dense":
                        momentum.zero_()
                    original_padding = (weight[rows:].view(torch.uint8).clone(), momentum[rows:].clone())
                    if use_ddr:
                        weight, momentum = weight.pin_memory(), momentum.pin_memory()
                    elif args.device == "npu":
                        weight, momentum = weight.to(device), momentum.to(device)
                    expected_w, expected_m = weight[:rows].cpu().clone(), momentum[:rows].cpu().clone()
                    context = (SinkhornDDRWorkspace(rows, device, chunk_rows=17, cpu_threads=1)
                               if use_ddr else nullcontext())
                    with context as workspace:
                        for iteration in range(1, 4):
                            grad = torch.randn(rows + padding, width, generator=generator)
                            if profile != "dense":
                                grad[::2].zero_()
                                grad[1] *= 1e-5
                                grad[:, 0].zero_()
                            if profile == "zero":
                                grad.zero_()
                            grad[rows:].fill_(100)
                            grad = grad.to(dtype)
                            expected_w, expected_m, expected_keep, direction = deepseek_step(
                                expected_w, expected_m, grad[:rows], recipe, device=device, return_direction=True)
                            original_grad = grad.view(torch.uint8).clone()
                            direction_max_abs = direction_relative_l2 = None
                            if use_ddr:
                                grad = grad.pin_memory()
                                keep = workspace.step_(weight, momentum, grad, recipe, valid_rows=rows)
                                candidate = workspace._direction[:rows].cpu() * math.sqrt(width)
                                delta = candidate - direction
                                direction_max_abs = delta.abs().max().item()
                                direction_relative_l2 = (delta.norm() / direction.norm().clamp_min(1e-30)).item()
                                torch.testing.assert_close(candidate, direction, rtol=1e-5, atol=1e-5)
                            else:
                                grad = grad.to(device)
                                keep = sinkhorn_step_(weight, momentum, grad, recipe, valid_rows=rows, chunk_rows=17)
                            got_w, got_m, keep = weight[:rows].cpu(), momentum[:rows].cpu(), keep.cpu()
                            torch.testing.assert_close(got_m, expected_m, rtol=2e-6, atol=2e-6)
                            if dtype == torch.float8_e4m3fn:
                                torch.testing.assert_close(got_w.view(torch.uint8), expected_w.view(torch.uint8), rtol=0, atol=0)
                            else:
                                torch.testing.assert_close(got_w, expected_w, rtol=3e-5, atol=2e-5)
                            torch.testing.assert_close(keep, expected_keep, rtol=0, atol=0)
                            assert torch.equal(weight[rows:].cpu().view(torch.uint8), original_padding[0])
                            assert torch.equal(momentum[rows:].cpu(), original_padding[1])
                            assert torch.equal(grad.cpu().view(torch.uint8), original_grad)
                            diff = (got_w.float() - expected_w.float())
                            records.append(dict(
                                device=args.device, candidate="ddr" if use_ddr else "generic",
                                width=width, dtype=str(dtype), profile=profile, recipe=recipe_name, step=iteration,
                                weight_max_abs=diff.abs().max().item(),
                                weight_relative_l2=(diff.norm() / expected_w.float().norm().clamp_min(1e-30)).item(),
                                momentum_max_abs=(got_m - expected_m).abs().max().item(),
                                weight_diff_bytes=(got_w.view(torch.uint8) != expected_w.view(torch.uint8)).sum().item(),
                                mask_diff_rows=(keep != expected_keep).sum().item(),
                                direction_max_abs=direction_max_abs, direction_relative_l2=direction_relative_l2,
                            ))
    with args.csv.open("w", newline="") as out:
        writer = csv.DictWriter(out, records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Passed {len(records)} steps on {args.device}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--csv", type=Path, required=True)
    compare(parser.parse_args())
