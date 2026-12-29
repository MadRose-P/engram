"""Render the scheduling example and the measured FP8 boundary using a local Chinese font."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).parent
INK = "#143047"
SUB = "#415d74"
GREEN = "#006d5a"
BLUE = "#2459a2"
OCHRE = "#a74c12"
BG = "#f5f8fb"


def page(height):
    fig = plt.figure(figsize=(12, height / 100), facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, value, size=14, color=INK, anchor="left"):
        ax.text(x, y, value, fontsize=size, color=color, va="center", ha=anchor)

    def box(x, y, w, h, fill="white", border="#d2dfe8", radius=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    edgecolor=border, linewidth=1.1, facecolor=fill))

    def arrow(x1, y1, x2, y2, color=SUB):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.45, color=color))

    def line(x, y, u, v, color=SUB, width=1.5):
        ax.plot([x, u], [y, v], color=color, linewidth=width, solid_capstyle="round")

    return fig, label, box, arrow, line


def schedule():
    fig, label, box, arrow, line = page(1170)
    label(48, 48, "五轮归一化里，每一轮要启动多少个核？", 23)
    label(48, 95, "以一张卡的 1,794 行为例   /   每行 256 列   /   硬件有 64 个向量核（AIV）", 14, SUB)

    def step(y, h, number, title):
        box(44, y, 1112, h)
        box(66, y + 17, 60, 36, INK, INK, 7)
        label(96, y + 35, number, 13, "white", "center")
        label(145, y + 36, title, 16.8)

    step(134, 178, "01", "先按 256 行分批：7 批装满，最后 2 行单独一批")
    for i in range(8):
        x = 70 + i * 134
        box(x, 202, 122, 51, "#e6f0fb" if i < 7 else "#fff1df", "none", 6)
        label(x + 61, 228, "256 行" if i < 7 else "2 行", 14, BLUE if i < 7 else OCHRE, "center")
    label(70, 280, "分批看本步打包的行数。未过筛的行仍在批内，只是对列平方和贡献零。", 13.6, SUB)
    arrow(600, 312, 600, 342)
    step(342, 254, "02", "8 批只需要 8 个核。原版还会启动另外 56 个空核")
    for i, (x, title, color) in enumerate(((70, "原版：启动 64 个核", BLUE), (625, "当前：只启动 8 个核", GREEN))):
        label(x, 420, title, 15.4, color)
        for j in range(64):
            left, top = x + j % 16 * 31, 447 + j // 16 * 24
            if j < 8:
                box(left, top, 25, 17, color, color, 3)
            elif not i:
                box(left, top, 25, 17, "#d9e3eb", "#d9e3eb", 3)
            else:
                box(left, top, 25, 17, "white", "#d2dfe8", 3)
        label(x, 565, "蓝色核有任务，灰色核只输出零" if not i else "绿色有任务，空框表示没有启动", 13, SUB)
    arrow(600, 596, 600, 626)
    step(626, 178, "03", "核内每次搬 16 行，算完自己负责的行，再交出一组列平方和")
    for j in range(16):
        box(72 + j * 34, 700, 28, 29, "#d6eee7", GREEN, 3)
    label(72, 767, "前 7 个核：每核搬 16 次，每次 16 行", 13.5, GREEN)
    box(666, 700, 28, 29, "#fff1df", OCHRE, 3)
    label(712, 715, "最后一个核只搬一次，读 2 行", 13.5, OCHRE)
    label(666, 767, "只处理有效行，不读下一批的数据", 13, SUB)
    arrow(600, 804, 600, 834)
    step(834, 209, "04", "卡内按原顺序相加：每核交 256 个数，只读有任务的核")
    for x, title, detail, color in [(72, "原版：读 64 组", "64 KiB，含 56 组零", BLUE),
                                     (407, "当前：读 8 组", "8 KiB，省去无效读取", GREEN),
                                     (786, "本卡仍交出 256 个数", "跨卡求和后更新列系数", INK)]:
        label(x, 930, title, 15, color)
        label(x, 972, detail, 13.3, SUB)
    line(366, 908, 366, 989, "#d2dfe8")
    arrow(686, 951, 754, 951, GREEN)
    label(72, 1014, "两版相加的有效行和先后顺序相同。图中 64 KiB 与 8 KiB 指读取量，并非分配的显存。", 12.6, SUB)
    label(48, 1092, "行数再多怎么办？", 15.8, GREEN)
    label(48, 1132, "71,299 行分成 279 批，64 个核全部启动。每核轮流领 4 或 5 批，依然每次搬 16 行。", 14)
    fig.savefig(ROOT / "sinkhorn_dynamic_schedule.png", dpi=160)
    plt.close(fig)


def rounding():
    a, b = json.loads((ROOT / "review-20261229-balance/rounding.json").read_text())[0]
    midpoint = (a["stored"] + b["stored"]) / 2
    assert b["fp32"] == midpoint < a["fp32"]
    fig, label, box, arrow, line = page(730)
    label(48, 46, "同一个权重，两种写回结果", 23)
    label(48, 92, f'卡 0   /   打包后的第 {a["row"]:,} 行、第 {a["col"]} 列（从 0 开始）', 14, SUB)
    box(44, 134, 1112, 223)
    label(74, 172, "相邻两个 FP8 数，中间没有别的 FP8 数可选", 16)
    for x, value, color, name in ((223, b["stored"], OCHRE, "均分版写到左边"),
                                  (600, midpoint, SUB, "两者的中点"),
                                  (977, a["stored"], BLUE, "DeepSeek 版本保留原值")):
        label(x, 225, name, 14.5, color, "center")
        label(x, 314, str(value), 14.5, color, "center")
        line(x, 258, x, 286, color, 3)
    line(223, 272, 977, 272)
    arrow(600, 349, 600, 390)
    box(44, 392, 1112, 263)
    label(74, 431, "放大中点右侧：两个结果是相邻的 FP32 数", 16)
    line(136, 538, 1064, 538)
    for x, item, color, desc in ((331, b, OCHRE, "均分版：恰好在中点"),
                                 (868, a, BLUE, "DeepSeek 版本：略偏右")):
        line(x, 521, x, 556, color, 3)
        label(x, 487, desc, 15, color, "center")
        label(x, 591, str(item["fp32"]), 14, color, "center")
    label(600, 628, f'相差约 {1e10 * (a["fp32"] - b["fp32"]):.2f} × 10⁻¹⁰', 13, SUB, "center")
    label(48, 694, f'上图两档相距 {a["stored"] - b["stored"]}。下图只放大中点附近，不与上图共用比例尺。', 13.7, SUB)
    fig.savefig(ROOT / "sinkhorn_rounding_boundary.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", help="Path to a Chinese font such as DroidSansFallback.ttf")
    font = parser.parse_args().font
    font_manager.fontManager.addfont(font)
    mpl.rcParams["font.family"] = ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()]
    schedule()
    rounding()
