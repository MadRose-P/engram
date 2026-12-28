"""Audit the four-card comparisons and reproduce the tables without accelerators."""
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent / "review-20261228-fork"


def read(stem):
    return json.loads((ROOT / (stem + ".json")).read_text())


def training():
    base = read("arPacked4")
    for name, backend in (("arPacked4", None), ("dsPacked4", "tilelang"), ("acPacked4", "ascendc")):
        run = read(name)
        for field in ("commit", "seed", "depth", "layers", "cards", "warmup", "steps", "train_sha256",
                      "distributed", "recipe", "storage", "hccl_algo", "rows_per_rank", "a5_yaml_sha256"):
            assert base[field] == run[field], field
        assert run["passed"] and len(run["ranks"]) == 4
        assert run["sparse_optimizer"] == ("SinkhornMomentum" if backend else "ActiveRowAdam")
        expected = dict(base["ops"])
        if backend:
            expected["sinkhorn_momentum"] = backend
        assert run["ops"] == expected
        for rank, ref in zip(run["ranks"], base["ranks"]):
            assert [t["initial"] for t in rank["tables"]] == [t["initial"] for t in ref["tables"]]
            assert rank["audit"]["used"].get("sinkhorn_momentum", {}).get("backend") == backend
            assert [step["step"] for step in rank["records"]] == list(range(7, 37))
            assert all(math.isfinite(step["loss"]) and math.isfinite(step["grad_norm"]) for step in rank["records"])
        elapsed = max(rank["elapsed_ms"] for rank in run["ranks"]) / 30
        slow = [max(step["table_ms"] for step in steps) for steps in zip(*(x["records"] for x in run["ranks"]))]
        assert math.isclose(elapsed, run["summary"]["mean_ms"])
        assert math.isclose(median(slow), run["summary"]["table_ms"][0])
        print(name, "step mean, table P50, table by tens:", *[round(x, 3) for x in
              (elapsed, median(slow), *(mean(slow[i:i+10]) for i in (0, 10, 20)))])


def replay():
    data = read("offloadphases4")
    assert data["passed"] and len(data["ranks"]) == 4 and data["cards"] == read("acPacked4")["cards"]
    for cases in zip(*data["ranks"]):
        count = cases[0]["rows"]
        for backend in ("official", "ascendc"):
            rows = [record for case in cases for record in case["records"] if record["backend"] == backend]
            assert all(r["selected"] == count for r in rows)
            wall = [r["wall_ms"] for r in rows if not r["event_ms"]]
            events = [r["event_ms"] for r in rows if r["event_ms"]]
            assert len(wall) == len(events) == 4 * data["repeats"]
            def avg(samples, keys):
                return mean(sum(record[key] for key in keys.split()) for record in samples)
            values = [avg(wall, k) for k in ("pack gather_w_cast gather_m", "h2d_w h2d_mg", "device_wall",
                                             "d2h_m d2h_mask d2h_w", "store_m select store_w", "total")]
            assert math.isclose(sum(values[:5]), values[5])
            values.extend(avg(events, k) for k in ("prepare screen", "balance scale", "row_reduce column_reduce",
                                                   "writeback"))
            print(count, backend, *[f"{v:.3f}" for v in values], f"CPU: {(values[0]+values[4])/values[5]:.1%}")


if __name__ == "__main__":
    training()
    replay()
