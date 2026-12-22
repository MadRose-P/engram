"""Draw a portable review figure from measured timings and MindStudio memory records."""
from argparse import ArgumentParser
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from summarize_sinkhorn_focus import MODES

LABELS = ("官方核·卸载", "双融合·卸载")
COLORS = ("#9E5125", "#007669")
INK, SUB, GRID = "#162C45", "#50647B", "#DCE5EB"


def render(root, font_path):
    summary = json.loads((root / "summary.json").read_text())
    step = json.loads((root / "step_memory.json").read_text())
    samples = json.loads((root / "samples.json").read_text())
    img = Image.new("RGB", (1560, 1450), "#F1F5F8")
    draw = ImageDraw.Draw(img)

    @lru_cache
    def font(size):
        return ImageFont.truetype(str(font_path), size)

    def label(x, y, text, size=22, color=INK, anchor="lm", bold=False):
        draw.text((x, y), text, font=font(size), fill=color, anchor=anchor, stroke_width=int(bold))

    def box(x, y, w, h, fill="white", radius=16):
        draw.rounded_rectangle((x, y, x + w, y + h), radius, fill=fill)

    def line(points, color=GRID, width=2):
        draw.line(points, fill=color, width=width)

    def legend(x, y):
        for i, name in enumerate(LABELS):
            box(x + i * 206, y - 7, 25, 14, COLORS[i], 3)
            label(x + 37 + i * 206, y, name, color=COLORS[i])

    a, b = (summary[m]["p50_ms"] for m in MODES)
    peaks = [summary[m]["core"]["peak"] / 1e9 for m in MODES]
    label(52, 57, "SinkhornMomentum   /   时间与显存花在哪里", 41, bold=True)
    label(52, 116, f"PTB  ·  {len(samples['ranks'])} 卡  ·  单卡分片 {samples['rows_per_rank']:,} 行 × 256  ·  FP8 权重 / FP32 动量 / BF16 梯度", 23, SUB)
    legend(1100, 64)
    box(40, 163, 1480, 461)
    label(76, 214, "01    单表设备更新", 30, bold=True)
    label(416, 215, f"{a['total']:.2f} → {b['total']:.2f} ms     耗时下降 {100*(1-b['total']/a['total']):.1f}%", 28, COLORS[1], bold=True)
    label(1475, 216, "第 12 步  /  层 1", 22, SUB, "rm")
    maximum = math.ceil(max(a["total"], b["total"]) / 10) * 10
    for tick in range(0, maximum + 1, 10):
        x = 320 + 910 * tick / maximum
        line([(x, 265), (x, 536)])
        label(x, 549, str(tick), 19, SUB, "mt")
    label(1260, 549, "ms", 19, SUB, "lt")
    for i, name in enumerate(("准备和过筛", "五轮归一化", "最终写回", "设备更新全段")):
        key = samples["phases"][i]
        y = 301 + 67 * i
        label(78, y, name, 24, bold=(i == 3))
        for j, record in enumerate((a, b)):
            w = record[key] * 910 / maximum
            box(320, y - 21 + 23*j, w, 18, COLORS[j], 3)
            label(332 + w, y - 13 + 23*j, f"{record[key]:.2f}", 18, COLORS[j])
        delta = b[key] - a[key]
        label(1470, y, f"{delta:+.2f} ms", 24, COLORS[1] if delta < 0 else COLORS[0], "rm", True)
    label(76, 590, "关闭 profiler。每次取各卡最大值，再取 10 次中位数。全段独立计时，不加总分段中位数。", 21, SUB)

    box(40, 650, 1480, 385)
    label(76, 699, "02    单表显存分配", 30, bold=True)
    label(416, 700, f"{peaks[0]:.2f} → {peaks[1]:.2f} GB     峰值减少 {peaks[0]-peaks[1]:.2f} GB", 28, COLORS[1], bold=True)
    label(1475, 700, "第 12 步  /  层 1", 22, SUB, "rm")

    def graph(origin, ceiling, duration, traces, labels):
        start, length = 190, 1240
        for tick in range(0, ceiling + 1, 5):
            y = origin - 200 * tick / ceiling
            label(start - 20, y, f"{tick} GB", 18, SUB, "rm")
            line([(start, y), (start + length, y)])
        for i in range(7):
            x = start + i * length / 6
            line([(x, origin), (x, origin + 5)], SUB, 2)
            label(x, origin + 15, f"{duration * i / 6:.0f} ms", 18, SUB, "mt")
        for k, pts in enumerate(traces):
            track = []
            for t, v in pts:
                x = start + t * length / duration
                y = origin - v * 200 / ceiling
                if track:
                    track.append((x, track[-1][1]))
                track.append((x, y))
            color = COLORS[k % 2]
            line(track, color, 4 if k < 2 else 2)
            if labels[k]:
                ix = int(length * .24)
                label(start + ix, track[-1][1] - 14, labels[k], 19, color, "mm")

    series = []
    for mode in MODES:
        m = summary[mode]["core"]
        start, stop = m["markers"][0][1], m["markers"][-1][2]
        events = [(0, samples["ranks"][0]["samples"][mode][0]["initial"] / 1e9)]
        events.extend(((t - start) / 1e6, v / 1e9) for t, v in m["allocated_events"] if start <= t <= stop)
        series.append(events + [((stop - start) / 1e6, events[-1][1])])
    limit = 6 * math.ceil(max(s[-1][0] for s in series) / 6)
    graph(930, 20, limit, series, ["", ""])
    peak_t, value = max(series[0], key=lambda p: p[1])
    x = 190 + 1240 * peak_t / limit
    y = 930 - 10 * value
    line([(x - 55, y), (x, y)], COLORS[0], 2)
    label(x - 67, y, f"写回峰值  {value:.2f} GB", 20, COLORS[0], "rm")
    label(490, 811, "准备后  /  1 × FP32", 19, COLORS[0])
    label(490, 878, "双融合  /  无整表 FP32 临时张量", 19, COLORS[1])
    label(76, 1004, "MindStudio  /  PTA Allocated  ·  rank 0  ·  按分配事件绘制。横轴从准备开始，含采集开销。", 21, SUB)
    box(40, 1060, 1480, 360)
    label(76, 1108, "03    整步显存", 30, bold=True)
    label(1475, 1108, "第 11 步  /  两张表", 22, SUB, "rm")
    data = [step["modes"][m]["points"] for m in MODES]
    series = [[(p[0] / 1e3, p[c] / 1e9) for p in points] for c in (1, 2) for points in data]
    limit = 300 * math.ceil(max(s[-1][0] for s in series) / 300)
    top = math.ceil(max(v for s in series for _, v in s) / 5) * 5
    graph(1340, top, limit, series, [f"整卡 {s[-1][1]:.2f} GB" for s in series[:2]] + ["", ""])
    for layer, begin, _ in step["modes"][MODES[0]]["layers_us"]:
        x = 190 + 1240 * begin / 1000 / limit
        label(x, 1206, f"层 {layer}", 19, SUB, "mm")
    label(76, 1399, "粗线：整卡已用，包含缓存。细线：张量已分配，轮询会漏掉瞬时峰值。上图用分配事件核对峰值。", 20, SUB)
    img.save(root / "overview.png", optimize=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("font", type=Path, help="A CJK font, e.g. Noto Sans CJK SC")
    args = parser.parse_args()
    render(args.root, args.font)
