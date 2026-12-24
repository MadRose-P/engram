"""Render the two-column review figure with embedded raster labels for GitHub."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw(font):
    font_manager.fontManager.addfont(font)
    mpl.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()]})
    fig = plt.figure(figsize=(12, 15.1), facecolor="#f7f9fc")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(1510, 0))
    ax.axis("off")
    ink = "#142e45"
    colors = dict(DS="#275da6", 适配="#ad5515", 共用="#52647b", 双融合="#00735d")

    def text(x, y, s, size, color=ink, align="center"):
        ax.text(x, y, s, color=color, ha=align, va="center", fontsize=size)

    def rect(x, y, w, h, bg, edge="none"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10",
                                    linewidth=1.05, facecolor=bg, edgecolor=edge))

    text(50, 49, "SinkhornMomentum   /   一张表如何更新", 23, align="left")
    text(50, 94, "同一卡上的本地分片   ·   每行 256 个数   ·   从梯度就绪到 FP8 权重写回", 13, "#52647b", "left")
    for x, label in [(315, "A   官方核·不卸载"), (885, "B   双融合·不卸载")]:
        rect(x-265, 135, 530, 63, ink)
        text(x, 166, label, 18, "white")

    def pair(i, left, right=None):
        y = 226 + 132 * i
        for x, (kind, title, detail) in [(315, left), (885, right or left)]:
            color = colors[kind]
            rect(x-265, y, 530, 103, "#ffffff", "#cddbe5")
            rect(x-245, y+14, 91, 34, color)
            text(x-199, y+31, kind, 12, "white")
            text(x-134, y+32, title, 14, ink, "left")
            text(x, y+74, detail, 12.4)
            if i < 8:
                ax.add_patch(FancyArrowPatch((x, y+103), (x, y+132), arrowstyle="-|>",
                                             mutation_scale=14, color="#75899c", lw=1.45))
        text(600, y+50, str(i+1).zfill(2), 10, "#52647b")

    pair(0, ("共用", "W、G、M 已在显存", "旧 W 是 FP8，G 是 BF16，旧 M 是 FP32"))
    pair(1, ("DS", "更新一次动量，计算 A", "每块 16 行；写回新 M 和整片 FP32 方向 A"),
            ("双融合", "更新一次动量，计算 A", "每块 16 行；A 留在片上，接着求行长度"))
    pair(2, ("适配", "独立行范数核", "每块 16 行；从显存重读 A，输出每行一个长度"),
            ("双融合", "仍在上一步的准备核内", "直接用 A 求长度；写回新 M 和每行一个长度"))
    pair(3, ("共用", "筛行：跨卡求和 1 次", "严格大于全表平均长度的 0.001 倍；r 为 0 或 1，c 为 1"))
    pair(4, ("DS", "每轮按行归一化，更新 r", "读取 A，算 r × A × c；累计各列平方和"),
            ("双融合", "每轮按行归一化，更新 r", "用 G 和新 M 重建 A，算 r × A × c；累计各列平方和"))
    pair(5, ("DS", "按核编号合计本卡的列平方和", "每卡得到 256 个 FP32 数，交给跨卡求和"),
            ("双融合", "按核编号合计本卡的列平方和", "TileLang 复用 DS 核；Ascend C 按相同顺序累加"))
    pair(6, ("共用", "每轮按列归一化，更新 c", "跨卡求和 1 次；全零列置零。第 05–07 步共做 5 轮"))
    pair(7, ("DS", "最后按行归一化，乘 16", "逐行读取 A、r、c，写回整片 FP32 最终方向 D"),
            ("双融合", "最后按行归一化，乘 16", "每块 16 行；重建 A，最终方向 D 留在片上"))
    pair(8, ("适配", "独立的权重更新核", "读 D 和旧 W；FP32 减法、限幅、转 FP8，写回 W"),
            ("双融合", "仍在上一步的写回核内", "直接用 D；FP32 减法、限幅、转 FP8，写回 W"))
    for x, (key, label) in zip([52, 313, 599, 890], [
            ("DS", "DeepSeek 原核"), ("适配", "项目适配核"), ("共用", "项目共用逻辑"), ("双融合", "双融合路径")]):
        rect(x, 1420, 83, 34, colors[key])
        text(x+41, 1437, key, 12, "white")
        text(x+95, 1437, label, 12, align="left")
    fig.savefig(Path(__file__).with_name("sinkhorn_flow.png"), dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font")
    draw(parser.parse_args().font)
