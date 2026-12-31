"""Recompute the Dec 31 four-card results without importing the NPU runtime."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

from verify_triton_training import BACKENDS, differences, metrics


def spread(values):
    return (max(values) - min(values)) / 1e6


def verify_balance(data):
    layouts = data["layouts"]
    assert len(set(map(sum, layouts.values()))) == 1
    assert sorted(layouts["observed"]) == sorted(layouts["rotate"])
    assert max(layouts["even"]) - min(layouts["even"]) <= 1
    assert len(data["ranks"]) == 4
    for layout, counts in layouts.items():
        for rank in data["ranks"]:
            assert rank["checks"][layout]["tr"] == [0, 0, 0]
        samples = {}
        for name in ("ds", "tr"):
            for mode, width in (("plain", 2), ("trace", 14)):
                values = [r["records"][mode][layout][name] for r in data["ranks"]]
                assert all(len(v) == data["repeat"] == 40 for v in values)
                assert all(len(row) == width and min(row) >= 0 for v in values for row in v)
                if mode == "plain":
                    samples[name] = [max(row[0] for row in batch) for batch in zip(*values)]
        ds, tr = samples.values()
        print(layout, counts, "max-rank P50", round(median(ds), 4), round(median(tr), 4),
              "paired wins", sum(a > b for a, b in zip(ds, tr)))


def replay(run):
    checks = []
    for rank in run["ranks"]:
        expected = [(i, layer, n) for i, rows in enumerate(rank["row_counts"], 1)
                    for n, layer in zip(rows, run["layers"], strict=True)]
        actual = rank["replay_checks"]
        assert expected == [(q["step"], q["layer"], q["rows"]) for q in actual]
        for q in actual:
            assert 0 <= q["kept"] <= q["rows"]
            assert q["errors"] == dict(mask=0, fp8=0, fp32=0, host_w=0, host_m=0), q
        checks.extend(actual)
    assert len(checks) == 720 and run["summary"] is None
    print("replayed", len(checks), "rows", sum(q["rows"] for q in checks),
          "kept", sum(q["kept"] for q in checks))


def diagnose(run):
    ranks = run["ranks"]
    steps = list(zip(*(r["records"] for r in ranks), strict=True))
    assert all(len(q["markers"]) == (2 if q["step"] % 4 in (0, 1) else 0) for s in steps for q in s)
    steps = [s for s in steps if s[0]["markers"]]
    assert len(steps) == 42
    print("max clock calibration window ms", max(
        a["width_ns"] for r in ranks for a in r["calibration"]) / 1e6)
    if run["timing"] == "collectives":
        for i, layer in enumerate(run["layers"]):
            batches = [[q["markers"][i] for q in step] for step in steps]
            for batch in batches:
                for op in batch:
                    assert [e["count"] for e in op["reductions"]] == [1] + [256] * 5
                    assert all(op["op_start_ns"] <= e["arrival_ns"] <= e["done_ns"] <= op["op_end_ns"]
                               for e in op["reductions"])
            def gap(field):
                return round(median(spread([field(op) for op in group]) for group in batches), 4)
            print("layer", layer, "arrival gap: start, six reductions, end",
                  gap(lambda op: op["op_start_ns"]),
                  [gap(lambda op: op["reductions"][j]["arrival_ns"]) for j in range(6)],
                  gap(lambda op: op["op_end_ns"]))
    elif run["timing"] == "parts":
        slow = [max(step, key=lambda r: r["table_end_ns"]) for step in steps]
        for row in slow:
            assert sum(sum(m["host"].values()) for m in row["markers"]) <= row["table_ms"] + 1e-4
        print("last writer, mean CPU timeline", {k: round(mean(
            sum(m["host"][k] for m in q["markers"]) for q in slow), 3) for k in slow[0]["markers"][0]["host"]},
              "total", round(mean(q["table_ms"] for q in slow), 3))
        print("last writer, mean stream timeline", {k: round(mean(
            sum(m[k] for m in q["markers"]) for q in slow), 3)
            for k in ("w_h2d", "mg_h2d", "operator", "select_d2h")})


def paired(run):
    assert run["summary"] is None and run["passed"]
    groups = list(zip(*(r["pairs"][6:] for r in run["ranks"]), strict=True))
    assert len(groups) == 84 and len(run["ranks"]) == 4
    for width in (1, 3):
        selected = [g for g in groups if len(g[0]["ds"]) == width]
        orders = Counter(tuple(g[0]) for g in selected)
        assert len(orders) == 6 and set(orders.values()) == {7}
        for g in selected:
            for sample in g:
                assert tuple(sample) == tuple(g[0]) and set(sample) == {"ds", "tr", "adam"}
                assert len(sample["ds"]) == len(sample["tr"]) == width and len(sample["adam"]) == 1
                assert all(min(x) > 0 for x in sample.values())
        for field in ("table", "device") if width == 3 else ("table",):
            names = ("ds", "tr") if field == "device" else ("ds", "tr", "adam")
            values = {k: [max(sum(r[k][1:]) if field == "device" else r[k][0] for r in g)
                          for g in selected] for k in names}
            wins = sum(a > b for a, b in zip(values["ds"], values["tr"]))
            print("marked", width == 3, field, {k: round(median(v), 4) for k, v in values.items()},
                  "wins", wins, "/", len(selected))


def verify(root):
    ref = json.loads((root / "ds_plain1.json").read_text())
    windows = json.loads((root / "windows.json").read_text())
    groups = {}
    for path in sorted(root.glob("*.json")):
        name = path.stem
        run = json.loads(path.read_text())
        if name == "windows":
            continue
        if name == "balance":
            verify_balance(run)
            continue
        assert run["steps"] == 90 and run["warmup"] == 6 and run["vp"] == 4
        backend = "tr" if name == "paired_adam_ds_tr" else name.split("_")[0]
        assert run["ops"].get("sinkhorn_momentum") == BACKENDS[backend]
        assert run["cards"] == windows[name]["cards"]
        for key in ("commit", "a5_yaml_sha256", "input_sha256", "seed", "layers", "batch", "length",
                    "recipe", "distributed", "storage", "hccl_algo", "sinkhorn_source_sha256"):
            assert run[key] == ref[key], (name, key)
        for rank, original in zip(run["ranks"], ref["ranks"], strict=True):
            assert rank["row_counts"] == original["row_counts"]
            assert [t["initial"] for t in rank["tables"]] == [t["initial"] for t in original["tables"]]
            assert rank["history"] == run["ranks"][0]["history"]
        print(name, run["cards"])
        print("timing window clean:", windows[name]["clean_timing_window"],
              "concurrent process observations:", len(windows[name]["concurrent_process_observations"]))
        if name == "paired_adam_ds_tr":
            assert windows[name]["clean_timing_window"]
            paired(run)
            continue
        if "replay" in name:
            replay(run)
            continue
        if not windows[name]["clean_timing_window"]:
            print("excluded from timing comparison")
            continue
        print("rows, mean step, table P50", metrics(run))
        if run["timing"] == "probe":
            tails = [m["writeback"] for r in run["ranks"] for q in r["records"] for m in q["markers"]]
            assert len(tails) == 336
            print("writeback stream P50, tails > 1 ms", median(t["stream"] for t in tails),
                  sum(t["before"] + t["stream"] + t["after"] > 1 for t in tails))
        if run["timing"]:
            diagnose(run)
        elif not name.startswith("adam"):
            groups.setdefault(run["cards"], {})[name] = run
    for name in ("ds_parts", "tr_parts", "ds_plain2", "ds_plain3", "tr_plain3", "adam_plain1"):
        path = root / f"{name}.json"
        window = windows[name]
        print(name, "cards:", window["cards"], "timing window clean:", window["clean_timing_window"],
              "concurrent process observations:", len(window["concurrent_process_observations"]),
              "failed:", window.get("failed", False))
        assert not window["clean_timing_window"]
        if path.exists():
            run = json.loads(path.read_text())
            assert run["cards"] == window["cards"]
    for group in groups.values():
        for (a, left), (b, right) in combinations(group.items(), 2):
            diff = differences(left, right)
            print(a, b, "mean/max/last absolute loss difference", *[round(v, 7) for v in
                  (mean(diff), max(diff), diff[-1])], "peak step", diff.index(max(diff)) + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).with_name("review-20261231-vp4"))
    verify(parser.parse_args().root)
