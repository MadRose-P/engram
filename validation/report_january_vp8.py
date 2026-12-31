"""Regenerate the VP8 handoff from completed runs. No NPU, weights or network required."""
from collections import Counter
import json
from itertools import combinations
from statistics import mean

from analyze_training_repeats import ROOT, difference, split_mean
from report_vp8_timing import report as report_timing
from verify_fsdp_a5_8p import verify

LABEL = {"adam": "主仓 ActiveRowAdam", "ds": "DeepSeek 版本", "tr": "双融合", "ac": "双融合外置版"}


def review(folder):
    plain, replay, timings = {}, {}, []
    for p in sorted(folder.glob("*-90-0-8-?.json")):
        name, mode, _, _, _, rep = p.stem.split("-")
        run = verify(p, retain_exceptions=True)
        if mode == "plain":
            assert run["timing"] is None and run["summary"] is not None
            plain[name, rep] = run
        elif mode == "replay":
            assert run["summary"] is None
            replay[name, rep] = run
        elif mode in ("parts", "operator", "collectives"):
            assert run["timing"] == mode
            timings.append(p)
    if not (plain or replay or timings):
        return
    lines = ["# 八卡十层，主仓串行卸载", "",
             "一张原尺寸表，384,006,168 行、256 列。按 A5 示例随机初始化，输入为固定的两图模板和随机文本。"
             "每版独立训练 90 步，前 10 步预热，保留全局梯度裁剪。不同机器的时间不合并。"]
    if plain:
        baseline = next(iter(plain.values()))
        rows = [mean(s[0] for s in r["rows"]) for r in baseline["ranks"]]
        lines += ["", "## 完整训练，不加设备计时标记", "",
                  "按进程 0～7 排列，每步平均命中行数：" + "、".join(f"{n:,.0f}" for n in rows) + "。", "",
                  "每格为单表更新中位数 / 训练均步，单位 ms。前者从优化器收到合并后的梯度到 CPU 表写完，"
                  "每步先取最慢进程。后者用最慢进程的连续 80 步总时间除以 80。缺测不参与汇总。", "",
                  "| 轮次 | " + " | ".join(LABEL.values()) + " |", "|---|---:|---:|---:|---:|"]
        for rep in sorted({"a", "b", "c"} | {r for _, r in plain}):
            values = []
            for name in LABEL:
                if (name, rep) not in plain:
                    values.append("缺测")
                    continue
                run = plain[name, rep]
                difference(baseline, run)
                a = run["summary"]
                values.append(f"[{a['table_ms'][0]:.2f} / {a['mean_ms']:.2f}]({name}-plain-90-0-8-{rep}.json)")
            lines.append(f"| {rep} | " + " | ".join(values) + " |")
        rounds = sorted(r for k, r in plain if k == "tr" and ("ds", r) in plain)
        if rounds:
            lines += ["", "同一轮内用 DeepSeek 版本减去双融合，正数表示双融合省时。"
                      "取各自累计最慢的进程，把均步拆为表更新与其余时间，三列都是均值，四舍五入前可以相加。", "",
                      "| 轮次 | 表更新省时 ms | 其余环节省时 ms | 整步省时 ms |",
                      "|---|---:|---:|---:|"]
            for rep in rounds:
                a, b = (split_mean(plain[k, rep]) for k in ("ds", "tr"))
                x, y = a[0] - b[0], a[1] - b[1]
                lines.append(f"| {rep} | {x:.3f} | {y:.3f} | {x+y:.3f} |")
        lines += ["", "单卡最高已分配显存取自训练步骤记录；主机内存只统计每个进程持有的表和优化器状态。", "",
                  "| 版本 | 单卡峰值范围 GB | CPU 上的表 GB | CPU 上的状态 GB |",
                  "|---|---:|---:|---:|"]
        for key, label in LABEL.items():
            cases = [r for (k, _), r in plain.items() if k == key]
            if not cases:
                continue
            rank = cases[0]["ranks"][0]
            peak = [r["summary"]["allocated_gb"] for r in cases]
            lines.append(f"| {label} | {min(peak):.3f}～{max(peak):.3f} | {rank['weight_bytes']/1e9:.3f} | "
                         f"{sum(rank['state_bytes'].values())/1e9:.3f} |")
        lines += ["", "## 独立训练的 loss 波动", "",
                  "同版本重跑和同轮跨版本分别比较。范数为裁剪前的全局梯度范数，裁剪分歧指只有一边超过 1.0。"
                  "第 1 步范数在第一次更新前产生。空白表示本次没有分歧。", "",
                  "| 比较 | 首次范数不同 | 首次裁剪分歧 | 最大绝对差（步） | 末 30 步平均绝对差 | 最后一步绝对差 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for x, y in combinations(sorted(plain), 2):
            if x[0] != y[0] and not (x[1] == y[1] and "ds" in (x[0], y[0])):
                continue
            d = difference(plain[x], plain[y])
            lines.append(f"| {LABEL[x[0]]} {x[1]} 与 {LABEL[y[0]]} {y[1]} | {d['first_norm'] or ''} | "
                         f"{d['first_clip'] or ''} | {d['maximum']:.6f}（{d['peak_step']}） | "
                         f"{d['last_third_abs']:.6f} | {d['last']:.6f} |")
    for (name, rep), run in replay.items():
        checks = [c for r in run["ranks"] for c in r["replay_checks"]]
        counts = Counter()
        for c in checks:
            counts.update(c["errors"])
        lines += ["", f"## [同梯度复算：{LABEL[name]} 与 DeepSeek 版本]({name}-replay-90-0-8-{rep}.json)", "",
                  f"共 {len(checks)} 次分片更新，{sum(c['rows'] for c in checks):,} 行次，"
                  f"{sum(c['kept'] for c in checks):,} 行次过筛。筛选、设备权重、设备动量、主机权重、主机动量不同的行次依次是 "
                  + "、".join(str(counts[k]) for k in ("mask", "fp8", "fp32", "host_w", "host_m")) + "。"
                  "同一行可能涉及多项，不能相加。该次训练额外执行了参考更新，不用于计时。"]
    if timings:
        report_timing(timings, folder / "timing.md")
        lines += ["", f"另有 {len(timings)} 组[训练内计时和逐卡 CSV](timing.md)。"
                  "只比较同一计时方式的结果；到达时差代表潜在等待，不能等同于通信硬件耗时。"]
    (folder / "vp8.md").write_text("\n".join(lines) + "\n")


def compare_inputs():
    paths = sorted(ROOT.glob("n*/*-replay-90-0-8-*.json"))
    if len(paths) < 2:
        return
    lines = ["# 第一次表更新前的输入", "",
             "同一进程编号逐一比较。列中是两次独立训练里摘要不同的分片数（共 8 片），"
             "并非误差大小。FP32 梯度已做全局裁剪，BF16 梯度取自实际送入设备核的张量。"
             "这里不比较不同机器之间的耗时。", "",
             "| 独立训练 | 命中行号 | 命中行的旧权重 | FP32 梯度 | BF16 梯度 |",
             "|---|---:|---:|---:|---:|"]
    for pa, pb in combinations(paths, 2):
        a, b = (json.loads(p.read_bytes()) for p in (pa, pb))
        difference(a, b)
        pairs = [(x["replay_checks"][0]["first_inputs"], y["replay_checks"][0]["first_inputs"])
                 for x, y in zip(a["ranks"], b["ranks"], strict=True)]
        counts = [sum(x[k] != y[k] for x, y in pairs) for k in ("rows", "weight", "grad", "packed_grad")]
        label = " 和 ".join(f"[{p.parent.name} {p.stem.split('-')[0]}]({p.relative_to(ROOT)})"
                           for p in (pa, pb))
        lines.append(f"| {label} | " + " | ".join(map(str, counts)) + " |")
    (ROOT / "first_inputs.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for directory in sorted(ROOT.glob("n*")):
        review(directory)
    compare_inputs()
