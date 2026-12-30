"""Check the archived four-rank runs and print comparable wall/stream and trainer metrics."""
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median

from verify_triton_training import BACKENDS, differences, metrics

ROOT = Path(__file__).parent / "review-20261230-single"


def read(stem):
    return json.loads((ROOT / f"{stem}.json").read_bytes())


def slowest(series):
    assert len(series) == 4
    assert all(isfinite(t) and t >= 0 for rank in series for t in rank)
    return [max(times) for times in zip(*series, strict=True)]


def operator(stem):
    d = read(stem)
    assert len(d["ranks"]) == 4
    for rank in d["ranks"]:
        if stem in ("before", "final"):
            assert len(rank["edges"]) == 36
        for _, _, checks in rank["edges"]:
            assert set(checks) == set(d["names"]) - {"ds"}
            assert all(diff == [0, 0, 0] for diff in checks.values())
    print(stem, d["cards"], d["names"], "wall P50/P95, event P50 in ms; Triton wins, time saved")
    for cases in zip(*(r["cases"] for r in d["ranks"]), strict=True):
        assert len({r["n"] for r in cases}) == 1
        for r in cases:
            assert set(r["diffs"]) == set(d["names"]) - {"ds"}
            assert all(diff == [0, 0, 0] for diff in r["diffs"].values())
        wall, result = {}, []
        for name in d["names"]:
            w, device = [slowest([[p[i] for p in r["ms"][name]] for r in cases]) for i in [0, 1]]
            assert len(w) == d["repeat"]
            wall[name] = w
            result.append("%.3f/%.3f/%.3f" % (median(w), sorted(w)[ceil(0.95 * len(w)) - 1], median(device)))
        wins = sum(a < b for a, b in zip(wall["tr"], wall["ds"], strict=True))
        saving = 1 - median(wall["tr"]) / median(wall["ds"])
        print(cases[0]["n"], *result, wins, f"{saving:.1%}")
    return d


def phases():
    d = read("parts")
    print("rows, backend, graph one/five; event prep, local x5, VP x6, screening+rescale, write (us)")
    assert d["source"] == read("final")["source"]
    groups = [{"prepare"}, {"local"}, {"threshold_sum", "column_sum"}, {"screen", "rescale"}, {"write"}]
    for cases in zip(*d["ranks"], strict=True):
        for name in ("ds", "tr", "ac"):
            samples = [slowest([r[k][name] for r in cases]) for k in ("one", "five")]
            for group in groups:
                samples.append(slowest([[sum(t for k, t in zip(d["fields"], ts, strict=True) if k in group)
                                         for ts in r["trace"][name]] for r in cases]))
            assert all(len(x) == d["repeat"] for x in samples)
            print(cases[0]["n"], name, *(round(median(x) * 1000, 1) for x in samples))


def paired():
    d = read("paired")
    ref = read("tr_4_48_random_140")
    assert d["passed"] and d["summary"] is None and d["commit"] == ref["commit"]
    assert d["input_sha256"] == ref["input_sha256"] and d["steps"] == 48
    for r, other in zip(d["ranks"], ref["ranks"], strict=True):
        assert len(r["pairs"]) == 48 and r["row_counts"] == other["row_counts"]
        assert [x["initial"] for x in r["tables"]] == [x["initial"] for x in other["tables"]]
    for name, win in read("windows").items():
        assert not win["during"] and not any(win["start"] <= t <= win["end"] for t in win["warnings"]), name
    for what, fn in [("device", lambda t: sum(t[1:])), ("offload", lambda t: t[0])]:
        samples = {}
        for tag in ("ds", "tr", "ac"):
            samples[tag] = slowest([[fn(s[tag]) for s in r["pairs"][d["warmup"]:]] for r in d["ranks"]])
            diff = [x - y for x, y in zip(samples["ds"], samples[tag], strict=True)]
            print(what, tag, "P50", round(median(samples[tag]), 3), "median paired saving",
                  round(median(diff), 3), "wins", sum(x > 0 for x in diff))


def compare_runs(suffix):
    """Use the rank defining mean step time for an additive decomposition of each run."""
    ref = read("ds_4_48_random_140")
    tables = {}
    for name in ("ds", "tr"):
        run = read(name + "_4_48_random_140" + suffix)
        assert run["ops"]["sinkhorn_momentum"] == BACKENDS[name]
        for key in ("commit", "vp", "input_sha256", "batch", "steps", "warmup", "recipe", "hccl_algo"):
            assert run[key] == ref[key]
        for rank, base in zip(run["ranks"], ref["ranks"], strict=True):
            assert rank["row_counts"] == base["row_counts"]
            assert [x["initial"] for x in rank["tables"]] == [x["initial"] for x in base["tables"]]
        _, step, table_p50 = metrics(run)
        owner = max(run["ranks"], key=lambda r: r["elapsed_ms"])
        table = mean(x["table_ms"] for x in owner["records"])
        tables[name] = slowest([[x["table_ms"] for x in r["records"]] for r in run["ranks"]])
        print(name, suffix, run["cards"], "step / table / rest means, table max-rank P50",
              *(round(x, 4) for x in (step, table, step - table, table_p50)))
    diff = [t - d for t, d in zip(tables["tr"], tables["ds"], strict=True)]
    print("Triton slower two-table steps", sum(x > 0 for x in diff), "of", len(diff))


def train():
    print("trainer: rows, mean step ms, two tables P50 ms, max/final loss delta vs DeepSeek")
    for batch in (32, 140):
        ref = read(f"ds_4_48_random_{batch}")
        for name in ("ds", "tr", "ac"):
            d = read(f"{name}_4_48_random_{batch}")
            assert d["ops"]["sinkhorn_momentum"] == BACKENDS[name]
            for field in ("input_sha256", "commit", "a5_yaml_sha256", "vp", "batch", "seed", "recipe",
                          "storage", "distributed", "hccl_algo", "attention_dim", "length", "model", "packages"):
                assert d[field] == ref[field]
            assert d["vp"] == 4 and d["batch"] == batch and d["commit"].startswith("1826a7c")
            for r, base in zip(d["ranks"], ref["ranks"], strict=True):
                assert r["row_counts"] == base["row_counts"] and r["source_ranges"] == base["source_ranges"]
                assert [x["initial"] for x in r["tables"]] == [x["initial"] for x in base["tables"]]
            diff = differences(d, ref)
            print(batch, name, d["cards"], *(round(x, 3) for x in metrics(d)), max(diff), diff[-1])
    shadow = read("tr_4_24_ptb_4_shadow")
    assert shadow["passed"] and shadow["summary"] is None
    assert shadow["commit"] == ref["commit"] and len(shadow["ranks"]) == 4
    for r in shadow["ranks"]:
        assert r["audit"]["used"]["sinkhorn_momentum"]["backend"] == "triton"
        assert [x[:2] for x in r["shadow_checks"]] == [[i, j] for i in range(1, 25) for j in (1, 4)]
        assert [x[2] for x in r["shadow_checks"]] == [n for counts in r["row_counts"] for n in counts]
    print("same-gradient shadow: 192 checks passed")


if __name__ == "__main__":
    for stem in ("before", "tile16", "tile32", "tile64", "final"):
        operator(stem)
    phases()
    train()
    paired()
    compare_runs("")
    compare_runs("_reverse")
