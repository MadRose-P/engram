"""Recompute the four-card A5 in-training measurements using the Python standard library."""
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from verify_triton_training import BACKENDS, differences, metrics

ROOT = Path(__file__).with_name("review-20261230-timing")
HOST = ("buffers", "w_gather", "w_send", "m_gather", "mg_send", "op_submit", "return", "m_write", "w_write")
STREAM = ("w_h2d", "mg_h2d", "operator", "select_d2h")


def read(path):
    return json.loads(path.read_bytes())


def validate(run, ref, tag, mode):
    rows, _, _ = metrics(run)
    assert run["steps"] == 86 and run["warmup"] == 6 and run["layers"] == [1, 4]
    assert run["vp"] == 4 and run["batch"] == 140 and run["timing"] == mode
    assert run["ops"]["sinkhorn_momentum"] == BACKENDS[tag]
    for field in ("commit", "a5_yaml_sha256", "seed", "sinkhorn_source_sha256", "input_sha256",
                  "attention_dim", "window_size", "hccl_algo", "distributed", "recipe", "storage"):
        assert run[field] == ref[field], field
    for rank, other in zip(run["ranks"], ref["ranks"], strict=True):
        assert rank["row_counts"] == other["row_counts"]
        assert [t["initial"] for t in rank["tables"]] == [t["initial"] for t in other["tables"]]
        assert not rank["pairs"] and not rank["shadow_checks"]
        for step in rank["records"]:
            markers = step["markers"]
            assert len(markers) == (2 if step["step"] % 4 in (0, 1) else 0)
            for data in markers:
                assert data["operator"] > 0 and isfinite(data["operator"])
                if mode == "operator":
                    assert set(data) == {"operator"}
                else:
                    assert set(data) == {*STREAM, "host"} and tuple(data["host"]) == HOST
                    assert all(0 <= t < step["table_ms"] for t in data["host"].values())
                    assert all(0 < data[k] < step["table_ms"] for k in STREAM)
            if mode == "parts" and markers:
                total = sum(sum(m["host"].values()) for m in markers)
                assert total <= step["table_ms"] + 1e-4
    return rows


def overhead(steps, key):
    # Compare only adjacent steps in each four-step cycle; both pairs have the same midpoint.
    v = [max(x[key] for x in step) for step in steps]
    delta = [(b + c - a - d) / 2 for a, b, c, d in zip(*(v[i::4] for i in range(4)), strict=True)]
    plain, timed = [v[i::4] + v[3-i::4] for i in (0, 1)]
    return mean(plain), mean(timed), median(plain), median(timed), mean(delta), median(delta)


def results(run):
    steps = list(zip(*(r["records"] for r in run["ranks"]), strict=True))
    marked = [s for s in steps if s[0]["markers"]]
    assert len(marked) == 40
    print("plain/timed means, plain/timed medians, four-step delta mean/median")
    for key in ("step_ms", "table_ms"):
        print(key, *[round(x, 3) for x in overhead(steps, key)])
    print("first, second, sum on each rank then max (P50), per-rank sum P50, min-rank sum P50")
    for field in (STREAM if run["timing"] == "parts" else ["operator"]):
        vals = [[[m[field] for m in r["markers"]] for r in s] for s in marked]
        cols = [median(max(r[i] for r in s) for s in vals) for i in (0, 1)]
        both = [[sum(r) for r in s] for s in vals]
        print(field, *[round(x, 3) for x in (*cols, median(map(max, both)),
                                             *map(median, zip(*both)), median(map(min, both)))])
    if run["timing"] == "parts":
        # CPU wall times are additive only on a single rank. Pick the slowest host update each step.
        critical = [max(s, key=lambda x: x["table_ms"]) for s in marked]
        sections = [mean(sum(m["host"][k] for m in s["markers"]) for s in critical) for k in HOST]
        wall = mean(s["table_ms"] for s in critical)
        print("host critical means", dict(zip(HOST, [round(x, 3) for x in sections])))
        print("other / total", round(wall - sum(sections), 3), round(wall, 3))


def verify(root=ROOT):
    ref = read(root / "ds_operator.json")
    windows = read(root / "windows.json")
    for mode in ("operator", "parts"):
        baseline = read(root / f"ds_{mode}.json")
        for tag in ("ds", "tr", "ac"):
            name = f"{tag}_{mode}"
            run = read(root / f"{name}.json")
            win = windows[name]
            assert win["exit"] == 0 and not any(win["start"] <= t <= win["end"] for t in win["warnings"])
            rows = validate(run, ref, tag, mode)
            print(name, run["cards"], round(rows), "max loss difference", max(differences(run, baseline)))
            results(run)


if __name__ == "__main__":
    verify()
