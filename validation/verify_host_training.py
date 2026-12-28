"""Check host staging runs and report per-step drift without importing the NPU runtime."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def check(root):
    def read(name):
        directory = root.parent / "review-20261228-fork" if name.endswith("Packed4") else root
        return json.loads((directory / (name + ".json")).read_text())

    windows = read("windows")["runs"]
    shadow = read("verifyV1")
    assert shadow["summary"] is None
    expected = [(i, layer) for i in range(1, 37) for layer in (1, 4)]
    for rank in shadow["ranks"]:
        assert [(step, layer) for step, layer, *_ in rank["shadow_checks"]] == expected
    print("Exact shadow checks:", sum(len(r["shadow_checks"]) for r in shadow["ranks"]))
    checks = read("compare_host")
    assert len(checks) == 12 and all(not (x["weight_mismatches"] or x["momentum_mismatches"]) for x in checks)
    target = read("fastV1")
    timings = {}
    for name, window in windows.items():
        data = read(name)
        assert data["passed"] and len(data["ranks"]) == 4
        for key in ("steps", "warmup", "seed", "train_sha256", "distributed", "recipe", "a5_yaml_sha256",
                    "layers", "rows_per_rank", "storage", "hccl_algo", "cards", "targets_per_step",
                    "attention_dim", "rope_dim", "window_size", "torch", "torch_npu", "packages"):
            assert data[key] == target[key], key
        backend = {"dsV1": "tilelang", "dsPacked4": "tilelang", "arPacked4": None, "adamV1": None}.get(name, "ascendc")
        ops = dict(target["ops"])
        if backend:
            ops["sinkhorn_momentum"] = backend
        else:
            del ops["sinkhorn_momentum"]
        assert data["ops"] == ops
        assert data["sparse_optimizer"] == ("SinkhornMomentum" if backend else "ActiveRowAdam")
        losses, norms = [], []
        for live, ref in zip(target["ranks"], data["ranks"]):
            assert live["cpus"] == ref["cpus"]
            assert live["source_ranges"] == ref["source_ranges"]
            assert ref["audit"]["used"].get("sinkhorn_momentum", {}).get("backend") == backend
            assert [x["initial"] for x in live["tables"]] == [x["initial"] for x in ref["tables"]]
            assert all(t["steps"] == 36 and t["initial"] != t["final"] for t in ref["tables"])
            history = ref.get("history") or [(r["step"], r["loss"], r["grad_norm"]) for r in ref["records"]]
            first = 7 if name.endswith("Packed4") else 1
            assert [x[0] for x in history] == list(range(first, 37))
            for (_, loss, norm), (_, other, grad) in zip(live["history"][first-1:], history, strict=True):
                losses.append(abs(loss - other))
                norms.append(abs(norm - grad))
        assert all(map(math.isfinite, losses + norms))
        print(name, f"steps {first}-36: loss abs mean/max, grad norm max, clip count:",
              mean(losses), max(losses), max(norms), sum(x[2] > float(data["recipe"]["clip_grad"]) for x in history))
        if window["during"]:
            print("  Timing excluded: concurrent device process observed")
            continue
        if data["summary"] is not None:
            rows = list(zip(*(r["records"] for r in data["ranks"])))
            assert len(rows) == 30
            elapsed = max(r["elapsed_ms"] for r in data["ranks"]) / 30
            table = median(max(x["table_ms"] for x in step) for step in rows)
            assert math.isclose(elapsed, data["summary"]["mean_ms"])
            assert math.isclose(table, data["summary"]["table_ms"][0])
            timings[name] = elapsed, table
            print("  step mean, update median, peak GB:", elapsed, table, data["summary"]["allocated_gb"])
    for old, new in (("acPacked4", "fastV1"), ("dsPacked4", "dsV1")):
        print(old, "to", new, "step and update reduction:",
              *(f"{1 - b / a:.2%}" for a, b in zip(timings[old], timings[new])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent / "review-20261228-staging")
    check(p.parse_args().root)
