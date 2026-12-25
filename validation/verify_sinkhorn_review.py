"""Offline review gate. Recompute all paired rank statistics without NPU libraries."""
from pathlib import Path
import csv
import io
import json
import math
from statistics import median
import zipfile

ROOT = Path(__file__).with_name("review-20261225-ends")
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
    require((d["prepare_buffers"], d["prepare_norms_per_vector"],
             d["writeback_buffers"], d["writeback_norms_per_vector"]) == (2, 1, 2, 16),
            file, "prepare and writeback schedules")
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


def stage_sweep(name):
    d = json.loads((ROOT / f"{name}.json").read_text())
    require((d["rows"], d["transfer"], d["buffers"], d["warmup"], d["repeats"]) ==
            (3000320, 16, 2, 16, 80), name, "stage settings")
    require(len(set(d["verified"])) == 17 and {1, 15, 16, 17, 65555} <= set(d["verified"]),
            name, "tail coverage")
    for profile in ("dense", "history"):
        if name == "paired":
            require(d["moved"][profile] > 0, profile, "unchanged FP8")
        for phase in ("prepare", "writeback"):
            sample = d["ms"][f"{profile}/{phase}"]
            variants = ["0", "1"]
            if name == "sweep":
                variants += ["2", "4"]
                if phase == "prepare":
                    variants += ["12", "14"]
            require(set(sample) == {b + v for b in ("T", "A") for v in variants}, name, phase, "variants")
            for key, values in sample.items():
                require(len(values) == d["repeats"] and all(math.isfinite(t) and t > 0 for t in values),
                        name, profile, phase, key, "samples")
            print(name, profile, phase, {k: round(median(v), 3) for k, v in sample.items()})


def mapped_reads():
    root = ROOT.with_name("review-20261225-ddr")
    for name, count in (("load1", 1), ("load2", 2), ("load4", 4), ("load4_split", 4)):
        d = json.loads((root / f"{name}.json").read_text())
        require(d["passed"] and len(d["ranks"]) == count and d["rows"] == 3000320 and
                d["width"] == 256 and d["chunk"] == 131072 and d["repeats"] == 18, name)
        for scope in ("load_m", "load_prepare", "exchange_prepare"):
            keys = ["dma", "copy"] if scope == "load_m" else ["dma", "copy", "fused"]
            for key in keys:
                samples = [r["samples"][scope][key] for r in d["ranks"]]
                times = [max(v) for v in zip(*samples, strict=True)]
                require(len(times) == d["repeats"] and all(math.isfinite(t) and t > 0 for t in times)
                        and median(times) == d["max_rank_median_ms"][scope][key], name, scope, key)
    ref = None
    for file, order in (("paired4", ["dma", "mapped"]), ("reverse4", ["mapped", "dma"])):
        d = json.loads((root / f"{file}.json").read_text())
        require(d["passed"] and [r["kind"] for r in d["runs"]] == order and
                (d["warmup"], d["steps"], d["microbatches"], d["max_norm"]) == (6, 36, 2, 1.0), file)
        for run in d["runs"]:
            ranks = run["ranks"]
            if ref is None:
                ref = run
            require(all(run[k] == ref[k] for k in ("losses", "norms", "final", "lookup", "control"))
                    and len(run["norms"]) == len(run["losses"]) == 36 and max(run["norms"][6:]) > 1
                    and len(ranks) == len(run["final"]) == 4, file, run["kind"], "clipped replay")
            records = list(zip(*(r["records"][6:] for r in ranks), strict=True))
            summary = run["summary"]
            require(len(records) == 30 and max(r["elapsed_ms"] for r in ranks)/30 == summary["mean_ms"]
                    and max(r["allocated"] for r in ranks)/1e9 == summary["allocated_gb"], file, "window")
            for key in ("step_ms", "after_grad_ms", "swap_span_ms", "head_wait_ms", "tail_wait_ms"):
                require(percentiles([max(r[key] for r in step) for step in records]) == summary[key], file, key)
            print(file, run["kind"], round(summary["mean_ms"], 3), round(summary["swap_span_ms"][0], 3))


def main():
    mapped_reads()
    stage_sweep("sweep")
    stage_sweep("paired")
    for p in (1, 2, 4):
        for name, verify in (("operator", operator), ("ptb", training)):
            file = ROOT / f"{name}{p}.json"
            verify(file, load(file), p)
    for key, p in (("live4", 4), ("live2", 2), ("native_only", 1)):
        file = ROOT / f"{key}.json"
        training(file, load(file), p)
    shared = ROOT / "ptb2.json"
    first = load(shared)
    repeat_file = ROOT / "ptb2_repeat.json"
    repeat = load(repeat_file)
    training(repeat_file, repeat, 2)
    for x, y in zip(first["runs"], repeat["runs"], strict=True):
        require((x["case"], x["backend"]) == (y["case"], y["backend"]) and
                x["losses"] == y["losses"] and x["final"] == y["final"], shared, "repeatability")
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
    print("PASS: mapped reads + clipped PTB, stage sweep + paired replay, 3 operator sweeps, 3 PTB runs + 1 repeat, 3 writeback controls, 2 edge reports, 3 traces")


if __name__ == "__main__":
    main()
