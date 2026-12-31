"""Check A5 VP8 runs and export rank completion times and six rendezvous as CSV."""
import argparse
import csv
from pathlib import Path
from statistics import median, mean

from verify_fsdp_a5_8p import verify
from verify_training_timing import overhead

NAMES = {"tilelang": "DeepSeek 版本", "triton": "双融合", "ascendc": "双融合外置版"}
MODES = {"operator": "只测算子", "parts": "细分卸载", "collectives": "六次求和"}


def spread(values):
    return (max(values) - min(values)) / 1e6


def analyze(run, csv_path):
    mode = run["timing"]
    ranks = run["ranks"]
    steps = list(zip(*(r["records"] for r in ranks), strict=True))
    assert run["warmup"] == 10 and len(steps) % 4 == 0
    widths = [a["width_ns"] for r in ranks for a in r["calibration"]]
    assert len(widths) == 16 and min(widths) > 0
    lag = [[] for _ in range(6)]
    spans, ops, tables, clocks = [], [], [], []
    rows = []
    for batch in steps:
        step = batch[0]["step"]
        assert all(len(x["markers"]) == int(step % 4 in (0, 1)) for x in batch)
        if not batch[0]["markers"]:
            continue
        markers = [r["markers"][0] for r in batch]
        origin = min(m["op_start_ns"] for m in markers)
        ops.append(max(m["operator"] for m in markers))
        tables.append(max(r["table_ms"] for r in batch))
        spans.append([spread([m[k] for m in markers]) for k in ("op_start_ns", "op_end_ns")] +
                     [spread([r[k] for r in batch]) for k in ("table_end_ns", "step_end_ns")])
        clocks.append([m["operator"] for m in markers])
        for rank, (rec, m) in enumerate(zip(batch, markers, strict=True)):
            assert 0 < m["operator"] < rec["table_ms"] <= rec["step_ms"]
            assert rec["table_end_ns"] <= rec["step_end_ns"]
            if mode == "parts":
                assert all(m[k] > 0 for k in ("w_h2d", "mg_h2d", "select_d2h"))
                assert 0 < sum(m["host"].values()) <= rec["table_ms"] + 0.001
            fields = [step, rank, ranks[rank]["rows"][step - 1][0], m["operator"],
                      *[(v - origin) / 1e6 for v in (m["op_start_ns"], m["op_end_ns"],
                                                    rec["table_end_ns"], rec["step_end_ns"])]]
            if mode != "collectives":
                rows.append(fields + [""] * 6)
                continue
            assert [r["count"] for r in m["reductions"]] == [1] + [256] * 5
            last = m["op_start_ns"]
            for i, event in enumerate(m["reductions"]):
                assert last <= event["arrival_ns"] <= event["done_ns"] <= m["op_end_ns"]
                last = event["done_ns"]
                arrivals = [other["reductions"][i]["arrival_ns"] for other in markers]
                wait = (max(arrivals) - event["arrival_ns"]) / 1e6
                if rank == 0:
                    longest = max(other["reductions"][i]["interval_ms"] for other in markers)
                    lag[i].append((spread(arrivals), longest))
                rows.append(fields + [i, event["count"], (event["arrival_ns"] - origin) / 1e6,
                                      (event["done_ns"] - origin) / 1e6, event["interval_ms"], wait])
    assert len(ops) == len(steps) // 2
    with csv_path.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["step", "rank", "rows", "op_ms", "op_start_ms", "op_end_ms", "table_end_ms",
                      "step_end_ms", "reduction", "fp32_count", "arrival_ms", "done_ms", "interval_ms",
                      "early_arrival_ms"])
        out.writerows(rows)
    return dict(op=median(ops), table=median(tables), span=list(map(median, zip(*spans))),
                by_rank=list(map(median, zip(*clocks))), width=max(widths) / 1000,
                lag=[list(map(median, zip(*v))) for v in lag if v],
                delta=overhead(steps, "table_ms")[-1],
                row_counts=[mean(x[0] for x in r["rows"]) for r in ranks])


def report(paths, destination):
    lines = ["# 八卡十层：训练内计时", "",
             "同机八卡各管一片原尺寸表。每次训练 90 步，前 10 步预热，后 80 步按不标记、标记、标记、不标记交替。"
             "每个区间取八卡最大值，再取 40 个标记步的中位数。算子包含六次跨卡求和。各组独立启动，只有同一计时方式可横向比较。", "",
             "| 记录 | 算子 ms | 整张表更新 ms | 标记对表更新的配对差 ms | 算子开始时差 ms | 算子结束时差 ms | CPU 写回完成时差 ms | 整步完成时差 ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    ref = None
    for path in sorted(paths, key=lambda p: p.stem.split("_", 1)[::-1]):
        run = verify(path)
        if ref is None:
            ref = run
        for k in ("commit", "dataset_sha256", "a5_yaml_sha256", "model_args", "recipe", "distributed",
                  "steps", "warmup", "seed", "hccl_algo", "cards"):
            assert run[k] == ref[k], k
        assert [r["rows"] for r in run["ranks"]] == [r["rows"] for r in ref["ranks"]]
        assert {k: v for k, v in run["ops"].items() if k != "sinkhorn_momentum"} == {
            k: v for k, v in ref["ops"].items() if k != "sinkhorn_momentum"}
        name = NAMES[run["ops"]["sinkhorn_momentum"]] + " · " + MODES[run["timing"]]
        csv_path = destination.parent / (path.stem + ".csv")
        result = analyze(run, csv_path)
        values = [result["op"], result["table"], result["delta"], *result["span"]]
        lines.append(f"| [{name}]({csv_path.name}) | " + " | ".join(f"{x:.3f}" for x in values) + " |")
        details += ["", f"### {name}", "", f"[原始记录]({path.name})。校时采样窗口最宽 {result['width']:.1f} 微秒。"
                    "按卡 0～7 排列，算子时长中位数（ms）：" + "、".join(f"{x:.3f}" for x in result["by_rank"]) + "。"]
        plain = [max(x["step_ms"] for x in step) for step in zip(*(r["records"] for r in run["ranks"]))
                 if not step[0]["markers"]]
        details += ["", f"未加标记步的整步时间中位数（每步取最慢卡）：{median(plain):.3f} ms。"
                    f"单卡已分配显存峰值：{run['summary']['allocated_gb']:.2f} GB。"]
        if result["lag"]:
            details += ["", "| 求和 | 八卡到达时差 P50 ms | 最长求和区间 P50 ms |", "|---|---:|---:|"]
            for i, (gap, total) in enumerate(result["lag"]):
                label = f"列平方和 {i}" if i else "行长度总和"
                details.append(f"| {label} | {gap:.3f} | {total:.3f} |")
        if run["timing"] == "parts":
            marked = [max(step, key=lambda x: x["table_ms"]) for step in zip(*(r["records"] for r in run["ranks"]))
                      if step[0]["markers"]]
            def avg(*keys):
                return mean(sum(x["markers"][0]["host"][k] for k in keys) for x in marked)
            details += ["", f"每步取整表更新最慢的进程，CPU 取行平均 {avg('w_gather', 'm_gather'):.3f} ms，"
                        f"CPU 写回平均 {avg('m_write', 'w_write'):.3f} ms。"]
            intervals = [median(max(step[i]["markers"][0][key] for i in range(8))
                                for step in zip(*(r["records"] for r in run["ranks"])) if step[0]["markers"])
                         for key in ("w_h2d", "mg_h2d", "select_d2h")]
            details += ["", "设备事件：W 搬入和转 FP8、M/G 搬入和整理、选值和回传的中位数依次为 "
                        + "、".join(f"{x:.3f}" for x in intervals) + " ms。与 CPU 工作可重叠。"]
    if ref:
        lines += ["", "卡 0～7 平均打包行数：" + "、".join(f"{n:,.0f}" for n in result["row_counts"]) + "。", "",
                  "配对差：每四步用中间两步均值减去两边两步均值，再取中位数。时差为同一步最晚减最早。"
                  "CSV 中时刻相对当步最早的算子开始，单位 ms。第 0 次求和为一个数，1～5 为各 256 个数。"
                  "early_arrival_ms 是相对最后一张卡提前到达的时长，表示潜在等待；interval_ms 包含等待、下发与通信。"
                  "设备时钟在训练前后映射到同一主机单调时钟，时差与校时窗口相近时不判断先后。"
                  "只有实际通过检查的组才列出，未列出不代表耗时为零。"]
    destination.write_text("\n".join(lines + details) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    report(args.runs, args.output)
