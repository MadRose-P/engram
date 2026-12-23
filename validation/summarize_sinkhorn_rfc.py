"""Recompute RFC metrics from raw rank samples, without importing accelerator libraries."""
import argparse
import json
import math
from pathlib import Path
from statistics import correlation, mean, median


def stats(values):
    values = sorted(values)
    return dict(p50=median(values), p95=values[math.ceil(.95 * len(values)) - 1], maximum=values[-1])


def dense(data):
    baseline, fused = data["runs"]
    comparison = fused["comparison"]
    if (any(len(r["raw_ms"]) != data["samples"] for r in (baseline, fused))
            or comparison["weight_elements"] != data["ranks"] * data["rows_per_rank"] * data["width"]
            or any(comparison[k] for k in ("weight_diff_bytes", "momentum_max_abs", "mask_diff_rows"))):
        raise ValueError("Unexpected dense output")
    return {r["mode"]: dict(**stats(r["raw_ms"]), peak_gb=r["peak_allocated_bytes"] / 1e9)
            for r in (baseline, fused)}


def scaling(data):
    shapes = [(1, 3000320), (2, 1500160), (4, 750080), (4, 3000320), (2, 3000320)]
    if data["reverse"]:
        shapes.reverse()
    if not data["complete"] or [(c["owners"], c["local_rows"]) for c in data["cases"]] != shapes:
        raise ValueError("Incomplete scaling sweep")
    results = {}
    for case in data["cases"]:
        ranks = case["ranks"]
        if len(ranks) != case["owners"]:
            raise ValueError("Missing rank")
        for rank in ranks:
            checks = rank["checks"]
            if not checks["official_hbm"]["changed"] or not (checks["official_hbm"] == checks["fused_hbm"] == checks["fused_ddr"]):
                raise ValueError("Inconsistent scaling output")
        key = f'{case["owners"]}x{case["local_rows"]}'
        metrics = results[key] = {}
        for name, columns in data["sample_columns"].items():
            samples = [r["samples_ms"][name] for r in ranks]
            if any(len(run) != data["repeats"] for run in samples):
                raise ValueError("Missing timing samples")
            metrics[name] = {}
            for i, col in enumerate(columns):
                maxima = [max(row[i] for row in step) for step in zip(*samples, strict=True)]
                for value, saved in zip(maxima, case["ms"][name][col]["raw"], strict=True):
                    if not math.isclose(value, saved, abs_tol=1e-6, rel_tol=1e-6):
                        raise ValueError("Rank maximum mismatch")
                metrics[name][col] = stats(maxima)
        a, b = [metrics[k]["core"]["p50"] for k in ("official_hbm", "fused_hbm")]
        metrics["core_reduction_pct"] = 100 * (1 - b / a)
    for key, metrics in results.items():
        count, rows = map(int, key.split("x"))
        for mode, col in [("official_hbm", "core"), ("fused_hbm", "core"), ("fused_ddr", "window")]:
            base = results["1x3000320"][mode][col]["p50"]
            measured = metrics[mode][col]["p50"]
            if rows * count == 3000320:
                metrics[mode].update(speedup=base / measured, efficiency=base / measured / count)
            if rows == 3000320:
                metrics[mode].update(delta_ms=measured - base, ratio=measured / base)
    return results


def placement(data):
    runs = data["runs"]
    cases = ["official_hbm", "fused_hbm", "fused_ddr"]
    if not data["passed"] or [r["case"] for r in runs] != cases + cases[::-1]:
        raise ValueError("Incomplete A/B/C comparison")
    for run in runs:
        if len(run["records"]) != data["steps"] or run["final"] != runs[0]["final"]:
            raise ValueError("Incomplete run or different final state")
        if any(a["loss"] != b["loss"] for a, b in zip(run["records"], runs[0]["records"], strict=True)):
            raise ValueError("Different PTB loss")
    results = {}
    for case in cases:
        selected = [r for r in runs if r["case"] == case]
        records = [s for r in selected for s in r["records"][data["warmup"]:]]
        entry = {k: stats(s[k] for s in records) for k in ("step_ms", "update_ms")}
        entry.update({k: max(s[k] for s in records) / 1e9 for k in
                      ("allocated", "reserved", "update_allocated", "before_update_allocated")})
        entry["device_sample_gb"] = max(u["max_bytes"] for r in selected for u in r["device_usage"]) / 1e9
        entry["targets_per_s"] = 1000 * data["targets_per_step"] / mean(s["step_ms"] for s in records)
        entry["round_step_ms"] = [median(s["step_ms"] for s in r["records"][data["warmup"]:]) for r in selected]
        results[case] = entry
    return results


def writeback(data):
    runs = data["runs"]
    if not data["passed"] or [r["case"] for r in runs] != ["official_hbm", "fused_hbm", "fused_ddr"] * 2:
        raise ValueError("Incomplete precision check")
    results = []
    expected = {}
    for i, run in enumerate(runs):
        if len(run["records"]) != data["steps"] or not math.isclose(run["weight_step"], (.00018, .00045)[i // 3]):
            raise ValueError("Unexpected writeback schedule")
        for record in run["records"]:
            tables = [t for rank in record["ranks"] for t in rank]
            key = run["weight_step"], record["step"]
            observed = record["loss"], [{k: v for k, v in t.items() if k != "before_fp8"} for t in tables]
            if len(tables) != 2 * data["ranks"] or expected.setdefault(key, observed) != observed:
                raise ValueError("Different gradient, state or loss")
            counts = {key: sum(t[key] for t in tables) for key in
                      ("kept", "changed_rows", "changed_elements", "changed_bytes")}
            if run["case"] == "official_hbm":
                counts["fp32_rows"] = sum(t["before_fp8"]["rows"] for t in tables)
                counts["max_abs_delta"] = max(t["before_fp8"]["max_abs_delta"] for t in tables)
            results.append(dict(case=run["case"], weight_step=run["weight_step"], step=record["step"], **counts))
    return results


def wait_times(data):
    results = {}
    if not data["passed"] or data["ranks"] != 4 or [r["barrier"] for r in data["runs"]] != [False, True]:
        raise ValueError("Incomplete wait diagnosis")
    natural, fenced = [run["records"] for run in data["runs"]]
    if len(natural) != data["steps"] or [r["loss"] for r in natural] != [r["loss"] for r in fenced]:
        raise ValueError("Missing or inconsistent wait samples")
    for run in data["runs"]:
        for layer in (0, 1):
            values = []
            for record in run["records"][6:]:
                tables = [rank[layer] for rank in record["ranks"]]
                if len(tables) != data["ranks"] or any(len(t["sums_ms"]) != 6 for t in tables):
                    raise ValueError("Incomplete collective trace")
                starts = [t["start_ns"] / 1e6 for t in tables]
                arrival = [s + t["h2d_ms"] + t["before_scalar_ms"] for s, t in zip(starts, tables, strict=True)]
                values.append(dict(start_spread=max(starts) - min(starts), arrival_spread=max(arrival) - min(arrival),
                                   fence=max(t["fence_ms"] for t in tables), scalar=max(t["sums_ms"][0] for t in tables),
                                   vectors=max(sum(t["sums_ms"][1:]) for t in tables),
                                   refresh=max(t["refresh_ms"] for t in tables) - min(t["refresh_ms"] for t in tables),
                                   d2h=max(t["d2h_ms"] for t in tables) - min(t["d2h_ms"] for t in tables)))
            key = ("fenced" if run["barrier"] else "natural") + ("_1" if layer == 0 else "_4")
            results[key] = {k: stats(v[k] for v in values) for k in values[0]}
            results[key]["arrival_scalar_r"] = correlation([v["arrival_spread"] for v in values],
                                                            [v["scalar"] for v in values])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent / "rfc-20261223")
    args = p.parse_args()
    reports = {}
    readers = {"dense": dense, "forward": scaling, "reverse": scaling, "wait4": wait_times, "wb2": writeback, "wb4": writeback,
               "ptb1": placement, "ptb2": placement, "ptb4": placement}
    for name, read in readers.items():
        data = json.loads((args.directory / f"{name}.json").read_text())
        reports[name] = read(data)
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
