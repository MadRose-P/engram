"""Recompute the eight-rank training window and compare matched inputs without an NPU."""
import json
import math
from pathlib import Path
from statistics import median
import sys


def verify(path):
    run = json.loads(path.read_text())
    ranks = run["ranks"]
    assert run["passed"] and len(ranks) == 8 and (run["steps"], run["warmup"]) == (5, 2)
    assert run["model_args"]["n_layers"] == 10 and run["model_args"]["engram_num_embeddings"] == [384006168]
    assert all(run["distributed"][p + "_parallel_size"] == 8 for p in ("fully_shard", "expert", "vocab"))
    assert run["recipe"]["clip_grad"] == 1.0
    backend = run["ops"].get("sinkhorn_momentum")
    assert run["optimizer"] == ("SinkhornMomentum" if backend else "ActiveRowAdam")
    states = ["momentum"] if backend else ["exp_avg", "exp_avg_sq"]
    for rank in ranks:
        assert rank["local_rows"] == 48_001_024 and rank["weight_bytes"] == 48_001_024 * 256 * 2
        assert rank["state_bytes"] == {k: rank["weight_bytes"] * 2 for k in states}
        assert rank["audit"]["used"].get("sinkhorn_momentum", {}).get("backend") == backend
        assert [step[0] for step in rank["history"]] == list(range(1, 6))
        assert len(rank["rows"]) == 5 and all(0 <= row[0] <= rank["local_rows"] for row in rank["rows"])
        assert [row["step"] for row in rank["records"]] == [3, 4, 5]
        for step, loss, norm in rank["history"]:
            assert math.isfinite(loss) and math.isfinite(norm)
            if step > 2:
                row = rank["records"][step - 3]
                assert (loss, norm) == (row["loss"], row["grad_norm"])
                assert 0 < row["table_ms"] <= row["step_ms"]
        assert math.isclose(sum(row["step_ms"] for row in rank["records"]), rank["elapsed_ms"])
    result = run["summary"]
    assert math.isclose(result["mean_ms"], max(r["elapsed_ms"] for r in ranks) / 3)
    for key in ("allocated", "reserved"):
        assert result[key + "_gb"] == max(row[key] for r in ranks for row in r["records"]) / 1e9
    for key in ("step_ms", "table_ms"):
        slowest = [max(r["records"][i][key] for r in ranks) for i in range(3)]
        assert result[key] == [median(slowest), max(slowest)]
    print(path.name, result, "final loss:", ranks[0]["history"][-1][1])
    return run


def main():
    runs = [verify(Path(name)) for name in sys.argv[1:]]
    if not runs:
        sys.exit("Pass one or more raw eight-rank training reports.")
    first = runs[0]
    for other in runs[1:]:
        for key in ("model_args", "seed", "recipe", "distributed", "a5_yaml_sha256", "dataset_sha256",
                    "commit", "hccl_algo", "cards"):
            assert first[key] == other[key], key
        assert {k: v for k, v in first["ops"].items() if k != "sinkhorn_momentum"} == {
            k: v for k, v in other["ops"].items() if k != "sinkhorn_momentum"}
        assert [r["rows"] for r in first["ranks"]] == [r["rows"] for r in other["ranks"]]
    print("Rows per rank per step:", [r["rows"] for r in first["ranks"]])


if __name__ == "__main__":
    main()
