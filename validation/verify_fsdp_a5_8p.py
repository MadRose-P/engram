"""Recompute the eight-rank training window and compare matched inputs without an NPU."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def verify(path, *, retain_exceptions=False):
    run = json.loads(path.read_text())
    ranks = run["ranks"]
    steps = run["steps"]
    measured = steps - run["warmup"]
    assert len(ranks) == 8 and measured > 0
    assert run["passed"] or (retain_exceptions and run["summary"] is None)
    assert run["warmup"] == (10 if run.get("timing") or
                             (steps >= 14 and "pretrained_weights" in run) else 2)
    assert run.get("pretrained_weights", False) is False
    assert run["model_args"]["n_layers"] == 10 and run["model_args"]["engram_num_embeddings"] == [384006168]
    assert all(run["distributed"][p + "_parallel_size"] == 8 for p in ("fully_shard", "expert", "vocab"))
    assert run["recipe"]["clip_grad"] == 1.0
    backend = run["ops"].get("sinkhorn_momentum")
    assert run["optimizer"] == ("SinkhornMomentum" if backend else "ActiveRowAdam")
    states = ["momentum"] if backend else ["exp_avg", "exp_avg_sq"]
    for rank in ranks:
        assert rank["history"] == ranks[0]["history"]
        assert rank["local_rows"] == 48_001_024 and rank["weight_bytes"] == 48_001_024 * 256 * 2
        assert rank["state_bytes"] == {k: rank["weight_bytes"] * 2 for k in states}
        assert rank["audit"]["used"].get("sinkhorn_momentum", {}).get("backend") == backend
        assert [step[0] for step in rank["history"]] == list(range(1, steps + 1))
        assert len(rank["rows"]) == steps and all(0 <= row[0] <= rank["local_rows"] for row in rank["rows"])
        assert [row["step"] for row in rank["records"]] == list(range(run["warmup"] + 1, steps + 1))
        for step, loss, norm in rank["history"]:
            assert math.isfinite(loss) and math.isfinite(norm)
            if step > run["warmup"]:
                row = rank["records"][step - run["warmup"] - 1]
                assert (loss, norm) == (row["loss"], row["grad_norm"])
                assert 0 < row["table_ms"] <= row["step_ms"]
        assert math.isclose(sum(row["step_ms"] for row in rank["records"]), rank["elapsed_ms"])
    result = run["summary"]
    if result is None:
        checks = []
        for rank in ranks:
            assert len(rank["replay_checks"]) == steps
            for i, check in enumerate(rank["replay_checks"]):
                assert check["step"] == i + 1 and check["rows"] == rank["rows"][i][0]
                assert 0 <= check["kept"] <= check["rows"]
                assert set(check["errors"]) == {"mask", "fp8", "fp32", "host_w", "host_m"}
                assert all(0 <= value <= check["rows"] for value in check["errors"].values())
                checks.append(check)
        failures = [check for check in checks if any(check["errors"].values())]
        assert run["passed"] == (not failures)
        print(path.name, "checks", len(checks), "rows", sum(c["rows"] for c in checks),
              "kept", sum(c["kept"] for c in checks), "failed checks", len(failures), failures[:2])
        return run
    assert math.isclose(result["mean_ms"], max(r["elapsed_ms"] for r in ranks) / measured)
    for key in ("allocated", "reserved"):
        assert result[key + "_gb"] == max(row[key] for r in ranks for row in r["records"]) / 1e9
    for key in ("step_ms", "table_ms"):
        slowest = [max(r["records"][i][key] for r in ranks) for i in range(measured)]
        assert result[key] == [median(slowest), sorted(slowest)[math.ceil(measured * .95) - 1]]
    print(path.name, result, "final loss:", ranks[0]["history"][-1][1])
    return run


def verify_updates(path, runs):
    check = json.loads(path.read_text())
    assert check["passed"] and "summary" not in check
    steps = check["steps"]
    match, = [r for r in runs if r["ops"] == check["ops"]]
    for key in match.keys() - {"summary", "ranks"}:
        assert match[key] == check[key], key
    ranks = check["same_gradient_checks"]
    assert len(ranks) == 8
    for rank, expected in zip(ranks, match["ranks"]):
        assert [item["step"] for item in rank] == list(range(1, steps + 1))
        assert [[item["rows"]] for item in rank] == expected["rows"]
        for item in rank:
            assert 0 <= item["zero_kept"] <= item["zero_rows"] <= item["rows"]
            assert 0 <= item["kept"] - item["zero_kept"] <= item["rows"] - item["zero_rows"]
    for key in ("rows", "zero_rows", "kept", "zero_kept"):
        print(key, [sum(r[i][key] for r in ranks) for i in range(steps)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--check-updates", type=Path, help="Separate training run with a reference replay")
    args = parser.parse_args()
    runs = [verify(path) for path in args.reports]
    first = runs[0]
    for other in runs[1:]:
        for key in ("model_args", "seed", "recipe", "distributed", "a5_yaml_sha256", "dataset_sha256",
                    "commit", "hccl_algo", "cards", "steps", "warmup"):
            assert first[key] == other[key], key
        assert {k: v for k, v in first["ops"].items() if k != "sinkhorn_momentum"} == {
            k: v for k, v in other["ops"].items() if k != "sinkhorn_momentum"}
        assert [r["rows"] for r in first["ranks"]] == [r["rows"] for r in other["ranks"]]
    print("Rows per rank per step:", [[rows[0] for rows in r["rows"]] for r in first["ranks"]])
    for i, left in enumerate(runs):
        for j, right in enumerate(runs[i + 1:], i + 1):
            history = zip(left["ranks"][0]["history"], right["ranks"][0]["history"])
            delta, step = max((abs(a[1] - b[1]), a[0]) for a, b in history)
            print(args.reports[i].stem, args.reports[j].stem, "max loss difference:", delta, "step:", step)
    if args.check_updates:
        verify_updates(args.check_updates, runs)


if __name__ == "__main__":
    main()
