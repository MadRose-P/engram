"""Compare whole independent trajectories; never treat steps of one run as replicates."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).with_name("review-20270104")


def first(a, b, predicate):
    return next((x[0] for x, y in zip(a, b, strict=True) if predicate(x, y)), None)


def difference(left, right):
    for key in ("commit", "cards", "seed", "a5_yaml_sha256", "model_args", "recipe", "distributed", "warmup", "timing",
                "dataset_sha256", "input_sha256", "steps", "hccl_algo", "storage"):
        assert left.get(key) == right.get(key), key
    for a, b in zip(left["ranks"], right["ranks"], strict=True):
        assert a.get("rows", a.get("row_counts")) == b.get("rows", b.get("row_counts"))
        assert [t["initial"] for t in a.get("tables", [])] == [t["initial"] for t in b.get("tables", [])]
    a, b = (x["ranks"][0]["history"] for x in (left, right))
    clip = left["recipe"]["clip_grad"]
    delta = [abs(x[1] - y[1]) for x, y in zip(a, b, strict=True)]
    assert all(x[0] == y[0] == i for i, (x, y) in enumerate(zip(a, b, strict=True), 1))
    # Loss and norm for step 1 are computed before either optimizer has run.
    result = dict(first_norm=first(a, b, lambda x, y: x[2] != y[2]),
                  first_clip=first(a, b, lambda x, y: (x[2] > clip) != (y[2] > clip)),
                  first_loss=first(a, b, lambda x, y: x[1] != y[1]),
                  maximum=max(delta), peak_step=delta.index(max(delta)) + 1, last=delta[-1],
                  mean_abs=mean(delta), last_third_abs=mean(delta[-(len(delta) // 3):]))
    if "validation" in left:
        for k in ("targets", "split", "sha256"):
            assert left["validation"][k] == right["validation"][k]
        result["valid_abs"] = abs(left["validation"]["loss"] - right["validation"]["loss"])
    return result


def split_mean(run):
    """Use the same rank, same time window and same statistic for additive accounting."""
    slow = max(run["ranks"], key=lambda r: r["elapsed_ms"])
    table = mean(s["table_ms"] for s in slow["records"])
    other = mean(s["step_ms"] - s["table_ms"] for s in slow["records"])
    assert abs(run["summary"]["mean_ms"] - (table + other)) < 1e-6
    return table, other


def report_ptb(runs):
    """Compare all same-card repetitions; the unit of replication is an entire run."""
    names = ("ds", "tr")
    rounds = sorted(rep for key, rep in runs if key == "ds" and ("tr", rep) in runs)
    for key in names:
        values = [runs[key, rep]["validation"]["loss"] for rep in rounds]
        if len(values) < 2:
            continue
        print(key, "validation range", min(values), max(values), "median", median(values))
        print(key, "within-backend peak training differences", [
            difference(runs[key, x], runs[key, y])["maximum"] for x, y in combinations(rounds, 2)])
    print("matched tr minus ds validation", [
        runs["tr", rep]["validation"]["loss"] - runs["ds", rep]["validation"]["loss"] for rep in rounds])


def main():
    groups = defaultdict(dict)
    for p in sorted(ROOT.glob("n*/*.json")):
        name, mode, length, batch, vp, rep = p.stem.split("-")
        if mode not in ("ptbeval", "plain", "ptb"):
            continue
        data = json.loads(p.read_bytes())
        assert data["passed"] and data["timing"] is None and data["steps"] == int(length)
        groups[p.parent.name, data["cards"], mode, length, batch, vp][name, rep] = data
    for group, runs in groups.items():
        print(group)
        if group[2] == "ptbeval":
            report_ptb(runs)
        for (name, rep), run in runs.items():
            hist = run["ranks"][0]["history"]
            print(name, rep, "mean table + other, first norm, clips, final loss, validation loss:",
                  *(round(n, 4) for n in split_mean(run)), hist[0][2],
                  sum(x[2] > run["recipe"]["clip_grad"] for x in hist), hist[-1][1],
                  run.get("validation", {}).get("loss"))
        for (x, y) in combinations(runs, 2):
            if x[0] == y[0] or (x[1] == y[1] and "ds" in (x[0], y[0])):
                print(x, y, difference(runs[x], runs[y]))


if __name__ == "__main__":
    main()
