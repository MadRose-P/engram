"""Offline review gate. Recompute all paired rank statistics without NPU libraries."""
from pathlib import Path
import csv
import io
import json
import math
from statistics import median
import zipfile

ROOT = Path(__file__).with_name("review-20261225-parallel")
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
    require(d["phases"] == ["prepare", "balance", "writeback", "device", "wall"], file, "phases")
    for i, phase in enumerate(d["phases"]):
        values = [max(rank[i] for rank in step) for step in rows]
        require(percentiles(values) == case["summary"][engine][phase], file, engine, phase)


def load(file):
    d = json.loads(file.read_text())
    schedule = (d["fused_transfer_rows"], d["buffers"], d["rows_per_vf"], d["norms_per_vector"])
    require(d["passed"] and schedule == (16, 4, 16, 16),
            file, "expected 16-row copies, four slots and packed row norms")
    return d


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
            if case["profile"] == "dense":
                before, peak, reserved = case["summary"][engine]["bytes_before_peak_reserved"]
                require(0 < before <= peak <= reserved, file, engine, "peak")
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
                and summary["reserved_gb"] == max(r["reserved"] for r in ranks)/1e9
                and all(summary[k] == percentiles([max(r[k] for r in s) for s in samples])
                        for k in ("step_ms", "after_grad_ms")),
                file, "timing")
        print(file.stem, run["case"], run["backend"], moves if live else round(mean, 3))
    require(all(x == lookups[0] for x in lookups) and all(lookups[0]), file, "lookup")


def interleave():
    d = json.loads((ROOT / "interleave.json").read_text())
    keys = ["oldtl", "asc0", "tile1", "asc1", "tile2", "asc2", "tile4", "asc4",
            "pairs", "asc20", "packed", "asc16"]
    require(d["passed"] and d["keys"] == keys and d["transfer"] == 16 and d["buffers"] == 4
            and d["warmup"] == 5 and d["rows_per_rank"] == 3000320, "interleave settings")
    for case, profile in zip(d["cases"], ("dense", "history"), strict=True):
        require(case["profile"] == profile and case["repeats"] == 48, profile, "sweep")
        ref = case["checks"]["oldtl"]
        for key in keys:
            require(case["checks"][key] == ref and ref[:3] == [0, 0, 0] and ref[3] > 0
                    and case["tail"][key] == [[0, 0, 0]] * 10, profile, key, "outputs")
            samples = case["samples"][key]
            require(len(samples) == case["repeats"] and all(len(r) == 5 and
                    all(math.isfinite(t) and t > 0 for t in r) for r in samples), profile, key, "samples")
        print(profile, "five rounds, P50 ms", {key: round(median(r[1] for r in case["samples"][key]), 3)
                                               for key in keys})


def main():
    interleave()
    for p in (1, 2, 4):
        for name, verify in (("operator", operator), ("ptb", training)):
            file = ROOT / f"{name}{p}.json"
            verify(file, load(file), p)
    for key, p in (("live4", 4), ("live2", 2), ("native_only", 1)):
        file = ROOT / f"{key}.json"
        training(file, load(file), p)
    sweep = ROOT / "operator4_repeat.json"
    again = load(sweep)
    operator(sweep, again, 4)
    for a, b in zip(load(ROOT / "operator4.json")["cases"], again["cases"], strict=True):
        require(a["checks"] == b["checks"], sweep, "repeatability")
    for key, world in (("ptb2_repeat", 2), ("ptb4_second", 4), ("ptb4_third", 4)):
        repeat = ROOT / f"{key}.json"
        extra = load(repeat)
        training(repeat, extra, world)
        original = load(ROOT / f"ptb{world}.json")
        for x, y in zip(extra["runs"], original["runs"], strict=True):
            require((x["case"], x["backend"]) == (y["case"], y["backend"]) and
                    x["losses"] == y["losses"] and x["final"] == y["final"], repeat, "repeatability")
    cases = {"dense", "threshold", "equal", "saturation", "zero_columns", "all_zero", "empty_owner"}
    for key in ("edge2", "edge4"):
        d = load(ROOT / f"{key}.json")
        require(len(d["checks"]) == (2 if key.endswith("4") else 1), key)
        require(d["tail_r_norm_partial_diff"] == dict.fromkeys(ENGINES[1:], [0, 0, 0]), key, "partial batch")
        for group in d["checks"]:
            require({(r["case"], r["backend"]) for r in group} ==
                    {(case, engine) for case in cases for engine in ENGINES}, key)
            for r in group:
                require(not any(r[k] for k in ("weight_diff", "momentum_diff", "mask_diff", "invalid")), key)
    with zipfile.ZipFile(ROOT / "mindstudio.zip") as z:
        require(z.testzip() is None, "corrupt profiler bundle")
        # Exclude the driver's initial barrier; only count collectives inside the update.
        stages = {
            "official": ("engram_sinkhorn_momentum_kernel", "engram_sinkhorn_step_kernel",
                         "engram_sinkhorn_step_reduce", "apply_direction_kernel"),
            "tilelang": ("momentum_norm_kernel", "recompute_step_kernel",
                         "engram_sinkhorn_step_reduce", "writeback_kernel"),
            "ascendc": ("Phase0", "balanceRows", "reduceColumns", "Phase2"),
        }
        for engine, (start, rows, reduce, end) in stages.items():
            require(engine + "/ascend_pytorch_profiler_0.db" in z.namelist(), engine, "profiler db")
            with z.open(engine + "/kernel_details.csv") as f:
                names = [r["Name"] for r in csv.DictReader(io.TextIOWrapper(f))]
            order = [key for name in names for key in (start, rows, reduce, "hcom_allReduce", end)
                     if key in name]
            require(order == ["hcom_allReduce", start, "hcom_allReduce"] +
                    [rows, reduce, "hcom_allReduce"] * 5 + [end], engine, "kernel trace", order)
            if engine == "official":
                require(all(any(sym in n for n in names) for sym in ("direction_norm_kernel", "finalize")),
                        engine, "official adapters")
    print("PASS: packed-norm sweep, 3 operator sweeps + 1 repeat, 3 PTB runs + 3 repeats, 3 writeback controls, 2 edge reports, 3 traces")


if __name__ == "__main__":
    main()
