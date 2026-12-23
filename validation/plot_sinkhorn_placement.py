"""One-page comparison of three PTB placements from results.json (Pillow + CJK font)."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def plot(root, font_path):
    results = json.loads((root / "results.json").read_text())
    names = ("官方核·不卸载", "双融合·不卸载", "双融合·卸载")
    a, b, c = data = [results["summary"][k] for k in ("official_hbm", "fused_hbm", "fused_ddr")]
    colors = ("#425C78", "#08796C", "#A45123")
    ink, sub = "#142C48", "#455D74"
    out = Image.new("RGB", (1500, 1010), "#F1F5F8")
    draw = ImageDraw.Draw(out)

    @lru_cache
    def font(size):
        return ImageFont.truetype(str(font_path), size)

    def text(x, y, value, size=22, color=ink, bold=False, anchor="lm"):
        draw.text((x, y), value, font=font(size), fill=color, anchor=anchor, stroke_width=int(bold))

    def panel(x, y, title, unit, values):
        draw.rounded_rectangle((x, y, x + 696, y + 302), 18, fill="white")
        text(x + 28, y + 42, title, 29, bold=True)
        text(x + 665, y + 42, unit, 21, sub, anchor="rm")
        scale = 324 / max(values)
        for i, v in enumerate(values):
            yy = y + 102 + i * 69
            text(x + 29, yy, names[i], 22, colors[i])
            draw.rounded_rectangle((x + 207, yy - 15, x + 207 + v * scale, yy + 15), 5, fill=colors[i])
            text(x + 665, yy, f"{v:,.2f}", 24, colors[i], True, "rm")

    text(48, 54, "两张 Engram 表，换核与卸载各带来什么", 41, bold=True)
    text(48, 113, "PTB  /  双卡  /  六层  /  每卡每表 3,000,320 行 × 256  /  相同输入和初始化", 23, sub)
    panel(40, 158, "01   更新前张量占用", "GB / 卡", [x["before_update"] / 1e9 for x in data])
    panel(764, 158, "02   训练整步张量峰值", "GB / 卡", [x["allocated"] / 1e9 for x in data])
    panel(40, 484, "03   双表更新耗时", "ms  ·  P50", [x["update_ms"]["p50"] for x in data])
    panel(764, 484, "04   完整训练步耗时", "ms  ·  P50", [x["step_ms"]["p50"] for x in data])
    for i, (base, trial, label) in enumerate(((a, b, "换核"), (b, c, "再卸载"))):
        dt = trial["step_ms"]["p50"] - base["step_ms"]["p50"]
        saved = (base["allocated"] - trial["allocated"]) / 1e9
        text(52, 842 + i * 58, label, 26, colors[i + 1], True)
        text(209, 842 + i * 58, f"每卡峰值减少 {saved:.2f} GB    /    每步耗时变化 {dt:+.2f} ms", 25, ink)
    text(52, 966, "时间取两卡较大值的中位数。显存取计时步最大值，含主干和两张表，不含分配器缓存。", 21, sub)
    out.save(root / "comparison.png", optimize=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("font", type=Path)
    args = parser.parse_args()
    plot(args.root, args.font)
