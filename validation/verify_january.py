"""Recompute the serial-offload measurements, retaining any numerical counterexamples."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from verify_triton_training import BACKENDS, differences, metrics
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
        if mode == "diag":
            for r in data["ranks"]:
                for d in r:
                    print(path.stem, d["weight"], d["momentum"], d["keep"], d["examples"][:1])
            continue
        if mode == "scan":
            sweep(data)
            continue
        if mode == "mesh":
            assert data["passed"]
            continue
        assert data["steps"] == int(length) and data["commit"].startswith("1826a7c")
        assert data["ops"].get("sinkhorn_momentum") == BACKENDS[name]
        if vp == "8":
            verify_eight(path)
        else:
            assert data["vp"] == int(vp) and data["batch"] == int(batch)
            if data["summary"] is not None:
                print(path.stem, [round(x, 4) for x in metrics(data)])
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
                delta = differences(ref, data)
                print(group, key, "max/step/last/mean", max(delta), delta.index(max(delta))+1, delta[-1], mean(delta))


if __name__ == "__main__":
    main()
