"""Recompute VP hash loads, slowest-owner wall times and event intervals offline."""
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent / "review-20261229-phases"


def hash_counts():
    report = json.loads((ROOT / "flashRows29.json").read_text())
    assert report["heads"] == 8 and report["orders"] == [2, 3, 4] and report["vp"] == 8
    profiles = {}
    for case in report["cases"]:
        key = case["length"], case["sequences"]
        windows = case["rows"]
        assert len(windows) == 12 and all(len(win) == 2 for win in windows)
        owners = [v for win in windows for table in win for v in table]
        assert len(owners) == 12 * 2 * 8
        assert all(sum(table) <= math.prod(key) * 24 for win in windows for table in win)
        profiles[key] = owners
        peaks = [max(table) for win in windows for table in win]
        print(key, "min/mean/max owners, mean busiest:", min(owners), round(mean(owners), 2),
              max(owners), round(mean(peaks), 2))
    return profiles


def summarize(path, profiles):
    data = json.loads(path.read_text())
    world = len(data["ranks"])
    assert world in (4, 8) and data["passed"] and data["cores"] == 64
    flash = profiles[4096, 8]
    expected = {"flash_mean": [round(mean(flash))] * world, "flash_skew": flash[:8]}
    if world == 4:
        expected.update(small=[1794] * 4, small_skew=[1581, 1582, 1897, 1890],
                        short=[round(mean(profiles[512, 8]))] * 4, flash_max=[max(flash)] * 4,
                        flash_skew=[flash[j] for j in (0, 2, 4, 7)])
    assert set(expected) == {case["name"] for case in data["ranks"][0]}
    print("VP", world, "case, impl, native P50/mean, CPU read, H2D, device, D2H, CPU store, fenced total,"
          " prep, balance, writeback, reduce1, reduce5 (ms)")
    for case in zip(*data["ranks"], strict=True):
        name = case[0]["name"]
        assert [x["rows"] for x in case] == expected[name]
        for rank in case:
            assert rank["name"] == name and len(rank["records"]) == 64
            assert len(rank["output_digest"]) == len(rank["input_digest"]) == 64
            for r in rank["records"]:
                assert r["wall"]["total"] > 0
                if r["mode"] != "native":
                    assert r["selected"] == rank["rows"] - math.ceil(rank["rows"] / 256)
                    assert 0 <= r["wall"]["total"] - sum(v for k, v in r["wall"].items() if k != "total") < 0.5
        for impl in ("tilelang", "ascendc"):
            output = []
            for mode, count in (("native", 12), ("fenced", 12), ("event", 8)):
                seq = [[r for r in c["records"] if r["impl"] == impl and r["mode"] == mode] for c in case]
                assert all([r["iteration"] for r in records] == list(range(count)) for records in seq)
                results = list(zip(*seq, strict=True))
                slow = [max(step, key=lambda r: r["wall"]["total"])["wall"] for step in results]
                if mode == "native":
                    output += [median(x["total"] for x in slow), mean(x["total"] for x in slow)]
                elif mode == "fenced":
                    for keys in (("gather_w", "gather_m"), ("submit_w", "finish_h2d"),
                                 ("device",), ("select_d2h",), ("scatter",), ("total",)):
                        output.append(mean(sum(x[k] for k in keys) for x in slow))
                else:
                    for keys in (("prepare", "screen"), ("balance", "scale"), ("writeback",),
                                 ("row_reduce",), ("column_reduce",)):
                        output.append(mean(sum(r["events"][k] for k in keys) for step in results for r in step))
            print(name, impl, *(f"{v:.3f}" for v in output))


if __name__ == "__main__":
    counts = hash_counts()
    for file in sorted(ROOT.glob("sparsePhases*.json")):
        summarize(file, counts)
