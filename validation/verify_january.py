"""Recompute the serial-offload measurements, retaining any numerical counterexamples."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from verify_triton_training import BACKENDS, losses, metrics
from verify_fsdp_a5_8p import verify as verify_eight

ROOT = Path(__file__).with_name("review-20270104")


def sweep(data):
    ranks = data["ranks"]
    assert len(ranks) == data["world"]
    failures = []
    for group in zip(*(r["samples"] for r in ranks), strict=True):
        n = group[0]["rows"]
        for rank, sample in enumerate(group):
            assert n == sample["rows"] == sample["checked_final_rows"]
            for section in ("device_errors", "final_errors"):
                for key, counts in sample[section].items():
                    if any(counts):
                        failures.append((rank, n, section, key, counts))

        def elapsed(field, key):
            samples = [r[field][key] for r in group]
            batches = list(zip(*samples, strict=True))
            assert len(batches) >= 8
            intervals = [max(t if field == "host_ms" else t[0] for t in row) for row in batches]
            assert min(intervals) > 0
            return round(median(intervals), 4)

        print(n, "serial", [elapsed("host_ms", key) for key in ("adam", "ds", "tr", "ac")],
              "device", [elapsed("device_ms", key) for key in ("ds", "tr", "ac")])
    assert data["passed"] == (not failures)
    print("precision exceptions:", failures)


def main():
    groups = defaultdict(dict)
    for path in sorted(ROOT.glob("n*/*.json")):
        data = json.loads(path.read_text())
        name, mode, length, batch, vp, rep = path.stem.split("-")
        if mode == "edge":
            checks = [v for rank in data for v in rank]
            assert len(checks) == 12 * len(data)
            assert all(not c["weight_mismatches"] and not c["momentum_mismatches"] for c in checks)
            print(path.stem, len(checks), "host checks")
            continue
        if mode in ("diag", "ordered", "residual", "rounded"):
            assert len(data["ranks"]) == 4
            for rank in data["ranks"]:
                case, = rank
                assert case["n"] == 524288 and case["seed"] == 1541
                assert case["inspect_vs_production"] == 0
                print(path.stem, "different elements (lengths, r1, direction, W, M, mask):",
                      case["stages"]["lengths"]["count"], case["stages"]["r1"]["count"],
                      case["direction"]["count"], case["weight"], case["momentum"]["count"], case["keep"])
            continue
        if mode in ("scan", "range", "precise", "refined"):
            sweep(data)
            continue
        if mode == "mesh":
            assert data["passed"]
            continue
        assert data["steps"] == int(length) and data["commit"].startswith("1826a7c")
        assert data["ops"].get("sinkhorn_momentum") == BACKENDS[name]
        if vp == "8":
            verify_eight(path, retain_exceptions=True)
        else:
            assert data["vp"] == int(vp) and data["batch"] == int(batch)
            if mode == "ptbreplay":
                assert data["summary"] is None and len(data["ranks"]) == 4
                checks = []
                for r in data["ranks"]:
                    expected = [(i, layer, n) for i, row in enumerate(r["row_counts"], 1)
                                for layer, n in zip(data["layers"], row, strict=True)]
                    assert [(c["step"], c["layer"], c["rows"]) for c in r["replay_checks"]] == expected
                    assert len(expected) == 2 * int(length)
                    checks.extend(r["replay_checks"])
                assert all(0 <= c["kept"] <= c["rows"] for c in checks)
                assert all(set(c["errors"]) == {"mask", "fp8", "fp32", "host_w", "host_m"} for c in checks)
                failures = [c for c in checks if any(c["errors"].values())]
                assert data["passed"] == (not failures)
                print(path.stem, len(checks), "checks", sum(c["rows"] for c in checks),
                      "rows", sum(c["kept"] for c in checks), "kept", "exceptions", failures[:2])
            elif data["summary"] is not None:
                print(path.stem, [round(x, 4) for x in metrics(data)])
            if mode == "ptbeval":
                v = data["validation"]
                assert v["split"] == "valid" and v["targets"] > 0 and data["input_kind"] == "ptb"
                assert math.isclose(v["perplexity"], math.exp(v["loss"]))
                print("held out", path.stem, v)
        groups[path.parent.name, mode, length, batch, vp, rep][name] = data
    for group, runs in groups.items():
        ref = runs.get("ds", next(iter(runs.values())))
        for key, data in runs.items():
            for field in ("cards", "input_sha256", "dataset_sha256", "seed", "recipe", "distributed",
                          "storage", "a5_yaml_sha256", "model_args", "warmup", "timing", "hccl_algo"):
                assert ref.get(field) == data.get(field), (group, key, field)
            for a, b in zip(ref["ranks"], data["ranks"], strict=True):
                assert a.get("row_counts", a.get("rows")) == b.get("row_counts", b.get("rows"))
                assert [t["initial"] for t in a.get("tables", [])] == [t["initial"] for t in b.get("tables", [])]
            if key != "ds" and "ds" in runs:
                if mode == "ptbeval":
                    for field in ("sha256", "targets"):
                        assert data["validation"][field] == ref["validation"][field]
                delta = [abs(x-y) for x, y in zip(losses(ref), losses(data), strict=True)]
                print(group, key, "max/step/last/mean", max(delta), delta.index(max(delta))+1, delta[-1], mean(delta))


if __name__ == "__main__":
    main()
