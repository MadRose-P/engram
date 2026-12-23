"""Validate and package the three layer-1 MindStudio captures without changing the databases."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import sqlite3
from zipfile import ZIP_DEFLATED, ZipFile

from summarize_sinkhorn_focus import inspect, LAYER_MARKERS, MODES


def check_trace(db, case):
    offload = case == "fused_ddr"
    markers = LAYER_MARKERS if offload else ["SinkhornMomentum"]
    mode = MODES[0] if case == "official_hbm" else MODES[1]
    stats, _ = inspect(db, markers, mode)
    tasks = db.execute("""
        SELECT t.startNs, t.endNs, t.streamId, t.taskId, k.value, n.value
        FROM TASK t JOIN STRING_IDS k ON k.id=t.taskType
        LEFT JOIN COMPUTE_TASK_INFO c USING(globalTaskId) LEFT JOIN STRING_IDS n ON n.id=c.name
        WHERE c.name IS NOT NULL OR k.value='MEMCPY_ASYNC' ORDER BY t.startNs
    """).fetchall()
    kernels = [t for t in tasks if t[5] is not None]
    first, last = kernels[0], kernels[-1]
    copies = [t for t in tasks if t[4] == "MEMCPY_ASYNC"]
    if bool(copies) != offload:
        raise ValueError(f"Unexpected DMA in {case}")
    stats["stream_ids"] = sorted(set(t[2] for t in tasks))
    stats["dma_tasks"] = len(copies)
    stats["large_fp32_allocations"] = db.execute(
        "SELECT count(*) FROM OP_MEMORY WHERE size=?", (3_000_320 * 256 * 4,)).fetchone()[0]
    stats["windows"] = {}
    for key, rows in (("h2d", [t for t in copies if t[1] <= first[0]]),
                      ("compute", kernels), ("d2h", [t for t in copies if t[0] >= last[1]])):
        if rows:
            stats["windows"][key] = dict(start_task=rows[0][3], end_task=rows[-1][3],
                                         duration_ms=(rows[-1][1] - rows[0][0]) / 1e6)
    return stats


def package(source, output):
    report = json.loads((source / "results.json").read_text())
    if not report["passed"] or len(report["runs"]) != 6:
        raise ValueError("Incomplete or non-equivalent training runs")
    output.mkdir(parents=True, exist_ok=True)
    stats = {}
    with ZipFile(output / "mindstudio-placement.zip", "w", ZIP_DEFLATED) as bundle:
        for case in ("official_hbm", "fused_hbm", "fused_ddr"):
            path, = (source / case).rglob("ascend_pytorch_profiler_0.db")
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
                stats[case] = check_trace(db, case)
            bundle.write(path, path.relative_to(source))
    copyfile(source / "results.json", output / "results.json")
    (output / "trace_summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.source, args.output)
