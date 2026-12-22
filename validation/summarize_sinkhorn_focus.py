"""Check the rank-0 MindStudio databases and summarize independent NPU event samples."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import median
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

MODES = ("baseline", "fused_prepare_writeback")
LAYER_MARKERS = ["stage_W_M_H2D", "SinkhornMomentum", "commit_W_M_D2H", "refresh_BF16_lookup"]
OFFICIAL = ["engram_sinkhorn_" + name + "_kernel_asc_kernel"
            for name in ("momentum", "step", "finalize", "step_reduce")]
FUSED = ["momentum_norm_kernel", "recompute_step_kernel_kernel", "writeback_kernel", OFFICIAL[-1]]


def timings(samples, mode):
    # The slowest rank can change between phases. Never add independent medians.
    by_rank = [rank["samples"][mode] for rank in samples["ranks"]]
    maxima = [[max(phase) for phase in zip(*(s["ms"] for s in group), strict=True)]
              for group in zip(*by_rank, strict=True)]
    return dict(zip(samples["phases"], map(median, zip(*maxima, strict=True)), strict=True))


def inspect(db, labels, mode):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Invalid SQLite database")
    markers = db.execute("""
        SELECT s.value, CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER)
        FROM PYTORCH_API p JOIN STRING_IDS s ON s.id=p.name
        WHERE s.value LIKE 'Engram/%' ORDER BY p.startNs
    """).fetchall()
    if [m[0] for m in markers] != ["Engram/" + label for label in labels]:
        raise ValueError(f"Unexpected update markers: {markers}")
    collectives = db.execute("""
        SELECT s.value, c.count FROM COMMUNICATION_OP c JOIN STRING_IDS s ON s.id=c.opType
        ORDER BY c.startNs
    """).fetchall()
    if ([count for _, count in collectives] != [1, 256, 256, 256, 256, 256]
            or not all("allreduce" in name.lower() for name, _ in collectives)):
        raise ValueError(f"Unexpected communications: {collectives}")
    tasks = db.execute("""
        SELECT s.value, c.globalTaskId, COUNT(DISTINCT n.value)
        FROM COMPUTE_TASK_INFO c JOIN STRING_IDS s ON s.id=c.name
        JOIN TASK_PMU_INFO p USING(globalTaskId) JOIN STRING_IDS n ON n.id=p.name
        WHERE n.value IN ('aiv_vec_ratio','aiv_scalar_ratio','aiv_mte2_ratio','aiv_mte3_ratio')
              AND p.value > 0
        GROUP BY s.value, c.globalTaskId
    """).fetchall()
    names = OFFICIAL if mode == "baseline" else FUSED
    hits = Counter(name for name, _, count in tasks if name in names and count == 4)
    if hits != dict(zip(names, (1, 5, 1, 5), strict=True)):
        raise ValueError(f"Incomplete AIV pipe counters: {hits}")
    # PTA+GE includes the PTA allocation again; never sum the two series.
    memory = db.execute("""
        SELECT timestamp, totalAllocated, totalReserved FROM MEMORY_RECORD m
        JOIN STRING_IDS s ON s.id=m.component WHERE s.value='PTA' ORDER BY timestamp, m.rowid
    """).fetchall()
    operators = db.execute("SELECT COUNT(*) FROM OP_MEMORY").fetchone()[0]
    if not memory or not operators:
        raise ValueError("Missing memory data")
    return dict(tasks=db.execute("SELECT COUNT(*) FROM COMPUTE_TASK_INFO").fetchone()[0],
                pipe_calls=sum(hits.values()), allreduce_counts=[c[1] for c in collectives],
                markers=markers, memory_events=len(memory), op_memory=operators,
                peak=max(r[1] for r in memory), reserved_peak=max(r[2] for r in memory)), memory


def analyze(source, output):
    samples = json.loads((source / "samples.json").read_text())
    ranks = samples["ranks"]
    if len(ranks) not in (2, 4) or any(len(r["sha256"]) != 4 or len(set(map(tuple, r["sha256"].values()))) != 1
                                      for r in ranks):
        raise ValueError("Missing or unequal replay outputs")
    result = {mode: dict(p50_ms=timings(samples, mode)) for mode in MODES}
    output.mkdir(parents=True, exist_ok=True)
    for name in ("samples.json", "step_memory.json"):
        copyfile(source / name, output / name)
    for window in ("core", "layer"):
        labels = samples["phases"][:-1] if window == "core" else LAYER_MARKERS
        paths = []
        for mode in MODES:
            path, = (source / window / mode).rglob("ascend_pytorch_profiler_0.db")
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
                stats, memory = inspect(db, labels, mode)
            if window == "core":
                stats["allocated_events"] = [[t, value] for t, value, _ in memory]
                if any(sample["peak"] != stats["peak"] for sample in ranks[0]["samples"][mode]):
                    raise ValueError("Allocator and core profiler peaks disagree")
            elif stats["peak"] != ranks[0]["layer"][mode]["peak"]:
                raise ValueError("Allocator and layer profiler peaks disagree")
            result[mode][window] = stats
            paths.append(path)
            print(window, mode, stats["tasks"], "tasks,", stats["memory_events"], "memory events")
        with ZipFile(output / f"mindstudio-{window}.zip", "w", ZIP_DEFLATED) as bundle:
            for path in paths:
                bundle.write(path, path.relative_to(source / window))
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for mode in MODES:
        print(mode, result[mode]["p50_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.output)
