"""Audit every rank of the normalization experiment using only the standard library."""
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent / "review-20261229-balance"
NAMES = ("official", "ref256", "candidate_run")


def check(data):
    ranks = data["ranks"]
    assert len(ranks) == 4 and data["cores"] == 64
    assert data["libraries"]["ref256"] != data["libraries"]["candidate_run"]
    peak = [0., 0., 0.]
    moved = 0
    uniform = data["candidate"] == "uniform"
    diff = []
    for idx, rank in enumerate(ranks):
        assert [c["n"] for c in rank["cases"]] == [1794, 9870, 71299, 86933]
        assert len(rank["stress"]) == (12 if data["queue"] == "2" else 0)
        assert len(rank["edges"]) == 14
        checks = [x["checks"] for x in rank["cases"]] + [x[-1] for x in rank["stress"] + rank["edges"]]
        for case_id, trial in enumerate(checks):
            for impl in ("ref256", "candidate_run"):
                dw, dm, dk, changes, abs_w = trial[impl]
                assert not (dm or dk), (impl, trial)
                if dw or abs_w:
                    assert impl == "candidate_run" and uniform
                    diff.append((idx, case_id, dw, abs_w))
            moved += trial["candidate_run"][3]
        for case in rank["cases"]:
            if data["queue"] == "1":
                assert not any(case["one_round_abs"]["ref256"])
                assert case["one_round_abs"]["candidate_run"][:2] == [0, 0]
            for impl in NAMES:
                rounds = case["rounds"][impl]
                assert len(rounds) == 5
                for row in rounds:
                    assert len(row) == 3 and all(0 <= v < 1e-5 for v in row)
                    if impl == "ref256" or not uniform:
                        assert not any(row)
                    peak = list(map(max, peak, row))
    assert diff == ([(0, 2, 1, 0.001953125)] if uniform and data["queue"] == "1" else [])
    assert moved > 0
    print("Changed FP8 positions across comparisons:", moved, "max relative r/c/sums:", peak)


def summary(data, metric):
    for owners in zip(*(rank["cases"] for rank in data["ranks"]), strict=True):
        stats = []
        for impl in NAMES:
            samples = [owner[metric][impl] for owner in owners]
            worst = [max(v if metric == "pair_us" else v[0] for v in step)
                     for step in zip(*samples, strict=True)]
            assert len(worst) == 36 and all(math.isfinite(x) and x > 0 for x in worst)
            stats.append((median(worst), sorted(worst)[math.ceil(0.95 * len(worst)) - 1]))
        print(owners[0]["n"], metric, *(f"{p50:.4f}/{p95:.4f}" for p50, p95 in stats),
              "vs DS / fixed:", *(f"{1 - stats[2][0]/s[0]:.2%}" for s in stats[:2]))


if __name__ == "__main__":
    required = {"ordered_device", "ordered_local", "ordered_repeat", "ordered_shadow", "rounding",
                "uniform_device", "uniform_local", "uniform_shadow", "pipeline_local", "ordered_contended"}
    assert {p.stem for p in ROOT.glob("*.json")} == required
    libraries = {}
    for path in sorted(ROOT.glob("*.json")):
        data = json.loads(path.read_text())
        if path.stem == "rounding":
            ref, cand = data[0]
            assert data[1:] == [[], [], []]
            assert ref["row"] == cand["row"] == 10108 and ref["col"] == cand["col"] == 27
            assert abs(ref["stored"] - cand["stored"]) == 0.001953125
            assert cand["fp32"] == (ref["stored"] + cand["stored"])/2 < ref["fp32"]
            print("Uniform split: reproduced round-to-nearest boundary", cand["fp32"])
            continue
        print(path.stem, data.get("cards"))
        if "libraries" in data:
            check(data)
            for impl, digest in data["libraries"].items():
                key = "ref256" if impl == "ref256" else data["candidate"]
                assert libraries.setdefault(key, digest) == digest
            contended = any("Concurrent" in line for line in data["window"])
            assert contended == (path.stem == "ordered_contended")
            if contended:
                print("Concurrent process: exclude timing")
                continue
            summary(data, "pair_us" if data["queue"] == "1" else "full_ms")
        elif "trainer" in data:
            assert data["passed"] and data["summary"] is None
            commit = {"ordered_shadow": "3eace2c", "uniform_shadow": "acc8541"}[path.stem]
            assert data["commit"].startswith(commit) and len(data["ranks"]) == 4 and data["steps"] == 180
            expected = [(i, layer) for i in range(1, data["steps"] + 1) for layer in (1, 4)]
            for rank in data["ranks"]:
                assert [tuple(x[:2]) for x in rank["shadow_checks"]] == expected
                assert all(math.isfinite(loss) and math.isfinite(norm) for _, loss, norm in rank["history"])
            print("Same-gradient comparisons:", len(expected)*4)
