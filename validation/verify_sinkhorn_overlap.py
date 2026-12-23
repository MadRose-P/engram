"""Recheck paired PTB states and drained timing windows using only recorded JSON."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def verify(path):
    report = json.loads(path.read_text())
    runs = {run["case"]: run for run in report["runs"]}
    if not report["passed"] or "serial" not in runs or len(runs) != len(report["runs"]) or len(runs) < 2:
        raise ValueError(f"Incomplete or repeated cases: {path}")
    steps, warmup = report["steps"], report["warmup"]
    serial = runs["serial"]
    result = {}
    for name, run in runs.items():
        if (len(run["losses"]) != steps or not all(map(math.isfinite, run["losses"]))
                or run["losses"] != serial["losses"]
                or run["final"] != serial["final"] or len(run["final"]) != report["ranks"]
                or len(run["ranks"]) != report["ranks"]):
            raise ValueError(f"State or loss mismatch: {name}")
        samples = []
        for rank, ref in zip(run["ranks"], serial["ranks"], strict=True):
            if name != "hbm" and (not rank["lookup"] or rank["lookup"] != ref["lookup"]):
                raise ValueError(f"Lookup mismatch: {name}")
            if rank["changed"] != ref["changed"] or (math.isclose(report["weight_step"], .00045)
                    and (len(rank["changed"]) != 2 or min(rank["changed"]) < 1)):
                raise ValueError(f"Failed live writeback control: {name}")
            records = rank["records"]
            if [s["step"] for s in records] != list(range(1, steps + 1)):
                raise ValueError(f"Missing step: {name}")
            if name not in ("serial", "hbm"):
                for row in records:
                    if row["tail_d2h_ms"] <= 0 or row["head_h2d_ms"] <= 0:
                        raise ValueError(f"Missing transfer: {name}")
                    if name in ("background", "side_background", "post_grad"):
                        for layer in (1, 4):
                            if row[f"layer{layer}_join_ms"] < 0 or row[f"layer{layer}_refresh_ms"] <= 0:
                                raise ValueError(f"Unfinished lookup: {name}")
            samples.append(records[warmup:])
        window = max(r["elapsed_ms"] for r in run["ranks"]) / (steps - warmup)
        summary = run["summary"]
        peak = max(r["allocated"] for r in run["ranks"]) / 1e9
        if window != summary["mean_ms"] or peak != summary["allocated_gb"]:
            raise ValueError(f"Inconsistent window or peak: {name}")
        for key in samples[0][0]:
            if key.endswith("_ms"):
                times = sorted(max(s[key] for s in row) for row in zip(*samples, strict=True))
                if [median(times), times[math.ceil(.95 * len(times)) - 1]] != summary[key]:
                    raise ValueError(f"Inconsistent {key}: {name}")
        result[name] = dict(mean_ms=window, p50_ms=summary["step_ms"][0], p95_ms=summary["step_ms"][1],
                            peak_gb=peak,
                            targets_per_s=report["targets_per_step"] * 1000 / window)
    return result


def refresh_windows(path):
    """Report the first and last layer's actual host work versus time spent joining it."""
    report = json.loads(path.read_text())
    for run in report["runs"]:
        if run["case"] not in ("background", "post_grad"):
            continue
        records = list(zip(*(rank["records"] for rank in run["ranks"]), strict=True))
        if "layer1_rows" not in records[0][0]:
            continue
        for start in range(report["warmup"], report["steps"], 30):
            rows = records[start:start + 30]
            stats = {}
            for layer in (1, 4):
                for field in ("rows", "refresh_ms", "join_ms"):
                    key = f"layer{layer}_{field}"
                    reduce = sum if field == "rows" else max
                    stats[key] = round(median(reduce(v[key] for v in step) for step in rows), 4)
            stats["step_ms"] = round(median(max(v["step_ms"] for v in step) for step in rows), 3)
            yield run["case"], start + 1, start + len(rows), stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(path.name)
        for case, values in verify(path).items():
            print(case, {k: round(v, 3) for k, v in values.items()})
        for case, start, stop, stats in refresh_windows(path):
            print(case, f"{start}-{stop}", stats)
