"""Recompute matched four-rank timings and loss differences from the saved json files."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent / "review-20261230-triton"
BACKENDS = {"ds": "tilelang", "tr": "triton", "ac": "ascendc", "adam": None}


def metrics(data):
    ranks = data["ranks"]
    steps = data["steps"]
    warmup = data["warmup"]
    vp = data["vp"]
    backend = data["ops"].get("sinkhorn_momentum")
    assert data["passed"] and len(ranks) == 4 and data["replicas"] * vp == 4
    assert data["distributed"]["vocab_parallel_size"] == vp
    assert data["distributed"]["vocab_data_parallel_size"] == 4 // vp
    assert data["rows_per_rank"] * vp == 12_001_280 and data["recipe"]["clip_grad"] == 1
    for rank in ranks:
        assert rank["audit"]["used"].get("sinkhorn_momentum", {}).get("backend") == backend
        assert len(rank["row_counts"]) == steps and all(len(x) == 2 for x in rank["row_counts"])
        assert [s for s, _, _ in rank["history"]] == list(range(1, steps + 1))
        assert all(math.isfinite(loss) and math.isfinite(norm) for _, loss, norm in rank["history"])
        assert [(x["step"], x["loss"], x["grad_norm"]) for x in rank["records"]] == [
            tuple(x) for x in rank["history"][warmup:]]
        assert len(rank["tables"]) == 2 and all(x["steps"] == steps for x in rank["tables"])
        assert math.isclose(rank["elapsed_ms"], sum(x["step_ms"] for x in rank["records"]))
        replicas = [r for r in ranks if r["source_ranges"] == rank["source_ranges"]]
        assert len(replicas) == 4 // vp
        assert all(r["tables"] == rank["tables"] and r["row_counts"] == rank["row_counts"] for r in replicas)
    rows = mean(sum(step) / 2 for rank in ranks for step in rank["row_counts"])
    full = max(r["elapsed_ms"] for r in ranks) / (steps - warmup)
    table = median(max(r["table_ms"] for r in step) for step in zip(*(r["records"] for r in ranks)))
    assert math.isclose(data["summary"]["mean_ms"], full)
    assert math.isclose(data["summary"]["table_ms"][0], table)
    return rows, full, table


def losses(data):
    return [x[1] for x in data["ranks"][0]["history"]]


def differences(a, b):
    assert a["input_sha256"] == b["input_sha256"]
    return [abs(x - y) for x, y in zip(losses(a), losses(b), strict=True)]


def describe(a, b):
    delta = differences(a, b)
    sections = [mean(delta[i:i+90]) for i in range(0, len(delta), 90)]
    return [*(round(x, 6) for x in sections), round(max(delta), 6), delta.index(max(delta)) + 1, round(delta[-1], 6)]


def verify_correctness(root):
    matrix = json.loads((root / "matrix1.json").read_text())
    assert len(matrix) == 4
    for rank, results in enumerate(matrix):
        assert [x["size"] for x in results] == [0, 1, 15, 16, 17, 75, 255, 256, 257, 1794, 9870, 71299]
        for case in results:
            assert case["rank"] == rank and case["n"] == (case["size"] or (17 if rank else 0))
            assert set(case["errors"]) == {"sinkhorn_momentum_triton", "sinkhorn_momentum_ascendc"}
            assert all(not any(err.values()) for err in case["errors"].values())
    shadow = json.loads((root / "tr_4_24_ptb_4_shadow.json").read_text())
    assert shadow["passed"] and shadow["summary"] is None and len(shadow["ranks"]) == 4
    for rank in shadow["ranks"]:
        assert rank["audit"]["used"]["sinkhorn_momentum"]["backend"] == "triton"
        checks = rank["shadow_checks"]
        assert [x[:2] for x in checks] == [[i, layer] for i in range(1, 25) for layer in (1, 4)]
        assert [x[2] for x in checks] == [n for counts in rank["row_counts"] for n in counts]
        assert all(0 <= x[3] <= x[2] <= x[4] and 0 <= x[5] <= x[2] for x in checks)
    cpu = json.loads((root / "cpu.json").read_text())
    assert cpu["rows_vp2"] == [n * 2 for n in cpu["rows_vp4"]]
    assert not any(cpu[k]["different"] for k in ("weight", "momentum"))
    print("12 packed cases per rank, 192 same-gradient checks and CPU replica replay passed")


def verify(root):
    verify_correctness(root)
    windows = json.loads((root / "windows.json").read_text())
    runs = {}
    by_input = {}
    by_layout = {}
    for path in sorted(root.glob("*_*.json")):
        data = json.loads(path.read_text())
        if "ranks" not in data or "vp" not in data or data["summary"] is None:
            continue
        runs[path.stem] = data
        tag = path.stem.split("_")[0]
        assert data["ops"].get("sinkhorn_momentum") == BACKENDS[tag]
        assert data["sparse_optimizer"] == ("ActiveRowAdam" if tag == "adam" else "SinkhornMomentum")
        workload = data["input_kind"], data["steps"], data["batch"]
        ref = by_input.setdefault(workload, data)
        for k in ("input_sha256", "a5_yaml_sha256", "recipe", "seed", "layers", "storage", "targets_per_step"):
            assert data[k] == ref[k], k
        assert {k:v for k,v in ref["ops"].items() if k != "sinkhorn_momentum"} == {
            k:v for k,v in data["ops"].items() if k != "sinkhorn_momentum"}
        for t, rows in enumerate(zip(*(r["row_counts"] for r in data["ranks"]))):
            for idx in range(2):
                total = sum(r[idx] for r in rows)
                assert total * ref["replicas"] == sum(r["row_counts"][t][idx] for r in ref["ranks"]) * data["replicas"]
        base = by_layout.setdefault((workload, data["vp"]), data)
        for x, y in zip(base["ranks"], data["ranks"]):
            assert x["row_counts"] == y["row_counts"] and x["source_ranges"] == y["source_ranges"]
            assert [t["initial"] for t in x["tables"]] == [t["initial"] for t in y["tables"]]
        timing = metrics(data)
        window = windows[path.stem]
        assert window["during_measurement"] == any(
            window["warmup_end"] <= t <= window["training_end"] for t in window["conflict_samples"])
        if window["during_measurement"]:
            print(path.stem, "excluded: concurrent device process")
        else:
            print(path.stem, data["cards"], *(round(x, 4) for x in timing))
    for key, data in runs.items():
        if data["input_kind"] == "ptb" and not key.startswith("ds_"):
            ref = runs.get(f'ds_{data["vp"]}_360_ptb_4')
            if ref:
                print(key, "vs DS", describe(data, ref))
    if "tr_4_360_ptb_4_repeat" in runs:
        print("Triton repeat", describe(runs["tr_4_360_ptb_4"], runs["tr_4_360_ptb_4_repeat"]))
    assert runs
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, default=ROOT, nargs="?")
    verify(parser.parse_args().directory)
