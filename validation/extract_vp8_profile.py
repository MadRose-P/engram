"""Extract the one profiled warmup sample, not the unrecorded steady-state collectives."""
import argparse
import csv
import json
from pathlib import Path


def extract(root, backend, rank):
    info, = root.glob(f"*/profiler_info_{rank}.json")
    folder = info.parent / "ASCEND_PROFILER_OUTPUT"
    if backend == "ds":
        names = ["direction_norm_kernel"] + ["engram_sinkhorn_step_reduce_kernel_asc_kernel"] * 5
        names.append("engram_sinkhorn_finalize_kernel_asc_kernel")
    else:
        names = ["_prepare"] + ["_sum_columns"] * 5 + ["_writeback"]
    with (folder / "kernel_details.csv").open() as f:
        kernels = [r for r in csv.DictReader(f) if r["Name"] in names]
    assert [r["Name"] for r in kernels] == names
    comm = json.loads((folder / "communication.json").read_bytes())["step7"]["collective"]
    reductions = [(k, v["Communication Time Info"]) for k, v in comm.items() if "allreduce" in k.lower()]
    for i, (left, right) in enumerate(zip(kernels, kernels[1:])):
        a = float(left["Start Time(us)"]) + float(left["Duration(us)"])
        b = float(right["Start Time(us)"])
        # Require a unique reduction in each interval, independently on every rank.
        (name, timing), = [(k, t) for k, t in reductions if a <= t["Start Timestamp(us)"] < b]
        yield [backend, "step7", rank, i, name.split("@")[0], left["Name"], right["Name"],
               timing["Start Timestamp(us)"], timing["Elapse Time(ms)"], timing["Wait Time(ms)"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ds", "tr", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    rows = [row for backend in ("ds", "tr") for rank in range(8)
            for row in extract(getattr(args, backend), backend, rank)]
    assert len(rows) == 96
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["backend", "profile", "rank", "round", "collective", "after_kernel",
                         "before_kernel", "start_us", "elapsed_ms", "profiler_wait_ms"])
        writer.writerows(rows)
