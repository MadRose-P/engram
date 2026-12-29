"""Replay the sparse trainer comparisons from archived records, without PyTorch."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def compare(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    ref = read("sparseAC")
    variant = read("windows")
    assert set(variant) == {"sparseAC", "sparseDS", "sparseAdam", "origHistory",
                            "sparseShadow", "sparseRepeat", "sparseAdamRetry"}
    assert ref["sinkhorn_source_sha256"] == "2565b17332d57a8fcd916001ffbafea4602e7a83968b09b37da65dc3d977cb42"
    n, start = ref["steps"], ref["warmup"]
    assert (n, start, len(ref["ranks"])) == (180, 6, 4)
    history = ref["ranks"][0]["history"]
    for name, window in variant.items():
        data = read(name)
        assert data["passed"] and len(data["ranks"]) == 4
        for k in ("seed", "steps", "warmup", "depth", "layers", "a5_yaml_sha256", "train_sha256",
                  "targets_per_step", "attention_dim", "rope_dim", "window_size", "storage",
                  "distributed", "recipe", "cards", "rows_per_rank", "hccl_algo", "torch", "torch_npu", "packages"):
            assert data[k] == ref[k], (name, k)
        backend = None if name.startswith("sparseAdam") else "tilelang" if name == "sparseDS" else "ascendc"
        ops = ref["ops"].copy()
        if backend:
            ops["sinkhorn_momentum"] = backend
        else:
            del ops["sinkhorn_momentum"]
        assert data["ops"] == ops
        assert data["sparse_optimizer"] == ("SinkhornMomentum" if backend else "ActiveRowAdam")
        assert (data["sinkhorn_source_sha256"] == ref["sinkhorn_source_sha256"]) == (name != "origHistory")
        trial = data["ranks"][0]["history"]
        assert [x[0] for x in trial] == list(range(1, n + 1))
        assert all(math.isfinite(loss) and math.isfinite(g) for _, loss, g in trial)
        for r, base in zip(data["ranks"], ref["ranks"], strict=True):
            assert r["history"] == trial
            assert r["row_counts"] == base["row_counts"] and len(r["row_counts"]) == n
            assert r["source_ranges"] == base["source_ranges"] and r["cpus"] == base["cpus"]
            assert r["audit"]["used"].get("sinkhorn_momentum", {}).get("backend") == backend
            assert [x["initial"] for x in r["tables"]] == [x["initial"] for x in base["tables"]]
            assert len(r["tables"]) == 2 and all(x["steps"] == n and x["initial"] != x["final"] for x in r["tables"])
            assert [(x["step"], x["loss"], x["grad_norm"]) for x in r["records"]] == list(map(tuple, trial[start:]))
        loss = [abs(a[1] - b[1]) for a, b in zip(history, trial, strict=True)]
        print(name, f"loss mean={mean(loss):.8f} max={max(loss):.8f} at {loss.index(max(loss))+1}",
              f"last={trial[-1][1]:.8f} last delta={loss[-1]:.8f}",
              "clips:", sum(x[2] > float(data["recipe"]["clip_grad"]) for x in trial),
              "peak grad norm:", max(trial, key=lambda x: x[2]))
        if name == "sparseShadow":
            assert data["summary"] is None
            union = shadow(data)
            assert union == sum(t["touched"] for r in read("origHistory")["ranks"] for t in r["tables"])
        elif not window["during"]:
            steps = list(zip(*(r["records"] for r in data["ranks"]), strict=True))
            elapsed = max(r["elapsed_ms"] for r in data["ranks"]) / len(steps)
            p50 = median(max(r["table_ms"] for r in step) for step in steps)
            assert math.isclose(elapsed, data["summary"]["mean_ms"])
            assert math.isclose(p50, data["summary"]["table_ms"][0])
            print(f"  step mean={elapsed:.3f}, update P50={p50:.3f} ms")
        else:
            print("  timing excluded: overlapping device processes")
    totals = [sum(map(sum, step)) for step in zip(*(r["row_counts"] for r in ref["ranks"]), strict=True)]
    print("Rows per step (two tables, four ranks), min/mean/max:", min(totals), mean(totals), max(totals))
    print("First/last 36 means, rows on step 180:", mean(totals[:36]), mean(totals[-36:]), totals[-1])
    cpu = read("cpuLoss")
    assert len(cpu["masked"]) == n and cpu["sparse"] == cpu["masked"]
    shards = read("cpuEdges")
    assert len(shards) == 4
    for rank, cases in enumerate(shards):
        assert [x["input_rows"] for x in cases] == [17, 1023 if rank else 0, 1, 0, 4097, 0]
        assert all(x["weight_mismatches"] == x["momentum_mismatches"] == 0 for x in cases)
        assert cases[2]["selected"] == 1 and cases[1]["missing"] == (rank == 0)


def shadow(data):
    checks = []
    for rank in data["ranks"]:
        rows = rank["shadow_checks"]
        assert [(x[0], x[1]) for x in rows] == [(s, layer) for s in range(1, 181) for layer in (1, 4)]
        assert [x[2] for x in rows] == [v for counts in rank["row_counts"] for v in counts]
        assert all(0 <= x[3] <= x[2] <= x[4] and 0 <= x[5] <= x[2] for x in rows)
        checks.extend(rows)
    print("  shadow checks:", len(checks), "BF16 zero rows:", sum(x[5] for x in checks))
    for step in (1, 36, 180):
        print("  step", step, "current, selected, union:",
              [sum(x[k] for x in checks if x[0] == step) for k in (2, 3, 4)])
    return sum(x[4] for x in checks if x[0] == 180)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent / "review-20261229-sparse")
    compare(p.parse_args().root)
