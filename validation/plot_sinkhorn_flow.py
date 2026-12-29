"""Render both two-column review figures with embedded raster labels for GitHub."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw(font, framework=False):
    font_manager.fontManager.addfont(font)
    mpl.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()]})
    steps = 11 if framework else 9
    height = 322 + steps * 132
    fig = plt.figure(figsize=(12, height / 100), facecolor="#f7f9fc")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")
    ink = "#142e45"
    colors = dict(主仓="#275da6", DS="#275da6", 适配="#ad5515", 共用="#52647b", 双融合="#00735d")

    def text(x, y, s, size, color=ink, align="center"):
        ax.text(x, y, s, color=color, ha=align, va="center", fontsize=size)

    def rect(x, y, w, h, bg, edge="none"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10",
                                    linewidth=1.05, facecolor=bg, edgecolor=edge))

    if framework:
        title = "FSDPTurbo   /   一张 Engram 表怎样更新"
        subtitle = "按行分片   ·   CPU 常驻 BF16 表   ·   编号相同的左右两格表示同一阶段"
        headers = ("主仓 Adam·卸载", "双融合·卸载")
        legend = [("主仓", "CPU 稀疏更新"), ("适配", "框架适配"), ("共用", "框架共用流程"), ("双融合", "NPU 计算")]
    else:
        title = "SinkhornMomentum   /   一张表如何更新"
        subtitle = "同一卡上的本地分片   ·   每行 256 个数   ·   从梯度就绪到 FP8 权重写回"
        headers = ("A   DeepSeek 版本·不卸载", "B   双融合·不卸载")
        legend = [("DS", "DeepSeek 原核"), ("适配", "项目适配核"), ("共用", "项目共用逻辑"), ("双融合", "双融合路径")]
    text(50, 49, title, 23, align="left")
    text(50, 94, subtitle, 13, "#52647b", "left")
    for x, label in zip((315, 885), headers):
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
            if i + 1 < steps:
                ax.add_patch(FancyArrowPatch((x, y+103), (x, y+132), arrowstyle="-|>",
                                             mutation_scale=14, color="#75899c", lw=1.45))
        text(600, y+50, str(i+1).zfill(2), 10, "#52647b")

    if framework:
        pair(0, ("共用", "前向：按行号查表", "由输入词算出行号，ElasticBuffer 取回 BF16 表行"))
        pair(1, ("共用", "反向：把行梯度送回持有者", "按行号合并同一行的贡献，得到稀疏 FP32 梯度"))
        pair(2, ("共用", "训练器：全局梯度裁剪", "主干和表梯度共同决定缩放比例，裁剪后再更新"))
        pair(3, ("共用", "调用组合优化器", "先由 AdamW 更新主干，再把裁剪后的梯度交给表优化器"))
        pair(4, ("共用", "CPU：选出本步的行", "按本步稀疏梯度行号选行，保留显式零行，缺席行冻结"))
        pair(5, ("主仓", "CPU：提取权重与两个矩", "取 BF16 权重、FP32 一阶矩和二阶矩"),
                ("适配", "CPU 到 NPU：按行取数", "按同一行序传 BF16 权重、FP32 动量与 BF16 梯度"))
        pair(6, ("主仓", "CPU：更新两个矩", "用梯度更新一阶矩，用梯度平方更新二阶矩"),
                ("适配", "NPU：构造更新输入", "保留 BF16 原值，权重转 FP8；不为历史行补零"))
        pair(7, ("主仓", "CPU：计算每个坐标的更新量", "用一阶矩和二阶矩计算，不做表内行列归一化"),
                ("双融合", "NPU：准备、筛行、归一化", "推进一次动量；筛行求和 1 次，列平方和求和 5 次"))
        pair(8, ("主仓", "CPU：更新本步各行的权重", "以 FP32 做减法，再把结果转成 BF16"),
                ("双融合", "NPU：最终按行归一化并写回", "片上重建方向，更新打包的 FP8 权重"))
        pair(9, ("主仓", "CPU：按原行号写回", "写回本步各行的权重和两个矩，其余行不变"),
                ("适配", "NPU 到 CPU：按原行号写回", "未过筛用原 BF16 值；权重与新动量回传完成再写表"))
        pair(10, ("共用", "完成表更新，进入下一步", "清理本步梯度，下一次查表读取更新后的主机表"))
    else:
        pair(0, ("共用", "W、G、M 已在显存", "旧 W 是 FP8，G 是 BF16，旧 M 是 FP32"))
        pair(1, ("DS", "更新一次动量，计算 A", "每块 16 行；写回新 M 和整片 FP32 方向 A"),
                ("双融合", "更新一次动量，计算 A", "每块 16 行；A 留在片上，接着求行长度"))
        pair(2, ("适配", "独立行范数核", "每块 16 行；从显存重读 A，输出每行一个长度"),
                ("双融合", "仍在上一步的准备核内", "逐行求长度；写回新 M 和每行一个长度"))
        pair(3, ("共用", "筛行：跨卡求和 1 次", "严格大于全表平均长度的 0.001 倍；r 为 0 或 1，c 为 1"))
        pair(4, ("DS", "按行更新 r，累计各列平方和", "读 1 行 A，单行开方、求倒数"),
                ("双融合", "按行更新 r，累计各列平方和", "读 16 行 G 和新 M，重建 A；16 行一起开方、求倒数"))
        pair(5, ("DS", "按核编号合计本卡的列平方和", "每卡得到 256 个 FP32 数，交给跨卡求和"),
                ("双融合", "按核编号合计本卡的列平方和", "每卡得到 256 个 FP32 数，交给跨卡求和"))
        pair(6, ("共用", "每轮按列归一化，更新 c", "跨卡求和 1 次；全零列置零。第 05–07 步共做 5 轮"))
        pair(7, ("DS", "最后按行归一化，乘 16", "逐行读取 A、r、c，写回整片 FP32 最终方向 D"),
                ("双融合", "最后按行归一化，乘 16", "重建 A；最多 16 行一起算系数，D 留在片上"))
        pair(8, ("适配", "独立的权重更新核", "读 D 和旧 W；FP32 减法、限幅、转 FP8，写回 W"),
                ("双融合", "仍在上一步的写回核内", "直接用 D；FP32 减法、限幅、转 FP8，写回 W"))

    for x, (key, label) in zip([52, 313, 599, 890], legend):
        rect(x, height - 90, 83, 34, colors[key])
        text(x+41, height - 73, key, 12, "white")
        text(x+95, height - 73, label, 12, align="left")
    filename = "sinkhorn_fsdp_flow.png" if framework else "sinkhorn_flow.png"
    fig.savefig(Path(__file__).with_name(filename), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font")
    font = parser.parse_args().font
    draw(font)
    draw(font, framework=True)
