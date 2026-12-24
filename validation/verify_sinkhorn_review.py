"""Offline review gate. Recompute all paired rank statistics without NPU libraries."""
from pathlib import Path
import csv
import io
import json
import math
from statistics import median
import zipfile

ROOT = Path(__file__).with_name("review-20261224")
ENGINES = ("official", "tilelang", "ascendc")
PLACEMENTS = {("official_hbm", "official"), ("fused_hbm", "tilelang"), ("fused_hbm", "ascendc"),
              ("fused_ddr", "tilelang"), ("fused_ddr", "ascendc")}


def require(condition, *context):
    if not condition:
        raise ValueError(context)


def percentiles(samples):
    require(all(math.isfinite(x) for x in samples), "nonfinite sample")
    return [median(samples), sorted(samples)[math.ceil(.95 * len(samples)) - 1]]


def timings(file, d, case, engine):
    rows = list(zip(*(r[engine] for r in case["ranks"]), strict=True))
    require(len(rows) == d["repeats"], file, "missing repeats")
    for i, phase in enumerate(d["phases"]):
        values = [max(rank[i] for rank in step) for step in rows]
        require(percentiles(values) == case["summary"][engine][phase], file, engine, phase)


def granularity(file, d, p):
    keys = [f"{e}_{n}" for n in (1, 2, 4, 8, 16, 32) for e in ENGINES[1:]]
    require(d["passed"] and d["world"] == p and d["order"] == keys and
            (d["width"], d["rows_per_rank"], d["cores"], d["buffers"], d["rows_per_vf"],
             d["warmup"], d["repeats"]) == (256, 3000320, 64, 4, 1, 5, 36), file, "schedule")
    require(d["tail_r_norm_partial_diff"] == dict.fromkeys(keys, [0, 0, 0]), file, "partial batch")
    for case, expected in zip(d["cases"], [("history", 1800, 225024), ("dense", 3000320, 3000320)], strict=True):
        require((case["profile"], case["hit_rows_per_rank"], case["kept_rows_per_rank"]) == expected
                and len(case["ranks"]) == p, file, "inputs")
        checks = case["checks"]
        require(checks["kept"] == expected[2] * p and checks["moved"] > 0 and
                checks["weight_momentum_mask_diff"] == dict.fromkeys(keys, [0, 0, 0]), file, "update")
        for key in keys:
            timings(file, d, case, key)
        print(file.stem, case["profile"], *(round(case["summary"][k]["balance"][0], 3) for k in keys))


def operator(file, d, p):
    expected = {"sparse": (450, 450), "history": (450, 56256), "long_history": (450, 675072),
                "busy": (675072, 675072), "dense": (750080, 750080)}
    shapes = [(name, 3000320) for name in expected]
    if p > 1:
        shapes.insert(0, ("history", 3000320 // p))
    require(d["world"] == p and d["repeats"] == 30 and d["warmup"] == 5 and
            [(c["profile"], c["rows_per_rank"]) for c in d["cases"]] == shapes, file, "shapes")
    for case in d["cases"]:
        hit, kept = (x * (case["rows_per_rank"] // 750080) for x in expected[case["profile"]])
        require(len(case["ranks"]) == p and hit == case["hit_rows_per_rank"]
                and kept == case["kept_rows_per_rank"], file, "nonzero/kept")
        for engine in ENGINES:
            check = case["checks"][engine]
            require(check == case["checks"]["official"] and check["kept"] == kept * p and check["moved"]
                    and not any(check[k] for k in ("weight_diff_bytes", "momentum_diff", "mask_diff")), file, engine)
            timings(file, d, case, engine)
        print(file.stem, case["profile"], case["rows_per_rank"],
              *(round(case["summary"][e]["device"][0], 3) for e in ENGINES))


def training(file, d, p):
    native = file.stem == "native_only"
    expected = {pair for pair in PLACEMENTS if not native or pair[1] == "ascendc"}
    live = "live" in file.stem or native
    require(d["ranks"] == p and d["depth"] == 6 and d["layers"] == [1, 4] and
            d["local_rows"] == 3000320 and d["targets_per_step"] == 512*p and
            math.isclose(d["weight_step"], .00045 if live else .00018) and
            (d["steps"], d["warmup"]) == ((5, 1) if live else (36, 6)), file, "configuration")
    require(len(d["runs"]) == len(expected) and
            {(x["case"], x["backend"]) for x in d["runs"]} == expected, file, "missing cases")
    if native:
        require(d["tilelang_imported"] is False, file, "unexpected import")
    ref = d["runs"][0]
    lookups = []
    for run in d["runs"]:
        ranks = run["ranks"]
        require(len(ranks) == len(run["final"]) == p and len(run["losses"]) == d["steps"] and
                all(math.isfinite(x) for x in run["losses"]) and run["losses"] == ref["losses"]
                and run["final"] == ref["final"], file, run["case"], "loss/state")
        require(all(len(r["records"]) == d["steps"] for r in ranks), file, "incomplete window")
        if run["case"] == "fused_ddr":
            lookups.append([r["lookup"] for r in ranks])
        moves = [sum(r["changed"][i] for r in ranks) for i in (0, 1)]
        require(all(r["changed"] == s["changed"] for r, s in zip(ranks, ref["ranks"], strict=True))
                and (all(moves) if live else not any(moves)), file, "writeback")
        samples = list(zip(*(r["records"][d["warmup"]:] for r in ranks), strict=True))
        mean = max(r["elapsed_ms"] for r in ranks)/len(samples)
        summary = run["summary"]
        require(summary["mean_ms"] == mean and summary["allocated_gb"] == max(r["allocated"] for r in ranks)/1e9
                and summary["step_ms"] == percentiles([max(r["step_ms"] for r in s) for s in samples]),
                file, "timing")
        print(file.stem, run["case"], run["backend"], moves if live else round(mean, 3))
    require(all(x == lookups[0] for x in lookups) and all(lookups[0]), file, "lookup")


def main():
    for p in (1, 2, 4):
        file = ROOT / f"granularity{p}.json"
        granularity(file, json.loads(file.read_text()), p)
    for prefix in ("", "block_"):
        for p in (1, 2, 4):
            for name, verify in (("operator", operator), ("ptb", training)):
                file = ROOT / f"{prefix}{name}{p}.json"
                d = json.loads(file.read_text())
                require(d["passed"] and d["ascendc_balance_rows"] == (16 if prefix else 1), file)
                verify(file, d, p)
    for key, p in (("live4", 4), ("block_live2", 2), ("native_only", 1)):
        file = ROOT / f"{key}.json"
        d = json.loads(file.read_text())
        require(d["passed"], file)
        training(file, d, p)
    cases = {"dense", "threshold", "equal", "saturation", "zero_columns", "all_zero", "empty_owner"}
    for key in ("edge2", "block_edge2", "block_edge4"):
        d = json.loads((ROOT / f"{key}.json").read_text())
        require(d["passed"] and len(d["checks"]) == (2 if key.endswith("4") else 1), key)
        for group in d["checks"]:
            require({(r["case"], r["backend"]) for r in group} ==
                    {(case, engine) for case in cases for engine in ENGINES}, key)
            for r in group:
                require(not any(r[k] for k in ("weight_diff", "momentum_diff", "mask_diff", "invalid")), key)
    with zipfile.ZipFile(ROOT / "mindstudio.zip") as z:
        require(z.testzip() is None, "corrupt profiler bundle")
        for engine, symbols in zip(ENGINES, (("direction_norm_kernel", "apply_direction_kernel"),
                                           ("momentum_norm_kernel", "writeback_kernel"),
                                           ("balanceRows", "reduceColumns")), strict=True):
            with z.open(engine + "/kernel_details.csv") as f:
                names = [r["Name"] for r in csv.DictReader(io.TextIOWrapper(f))]
            require(all(any(sym in n for n in names) for sym in symbols), engine, "kernel trace")
    print("PASS: 3 transfer sweeps, 6 operator sweeps, 6 PTB runs, 3 writeback controls, 3 edge reports, 3 traces")


if __name__ == "__main__":
    main()
