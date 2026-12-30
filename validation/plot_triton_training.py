"""Plot individual and window-averaged loss differences for the four-rank runs."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib import font_manager

from verify_triton_training import ROOT, differences, losses


def plot(root, font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False, "text.color": "#183751",
                         "axes.labelcolor": "#183751", "xtick.color": "#435875", "ytick.color": "#435875"})
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    ds, tr, ac, repeat = [read(key) for key in ("ds_4_360_ptb_4", "tr_4_360_ptb_4",
                                                "ac_4_360_ptb_4_clean", "tr_4_360_ptb_4_repeat")]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.6), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1.15, 1]})
    fig.subplots_adjust(left=.082, right=.97, top=.835, hspace=.47, bottom=.105)
    fig.text(.075, .946, "四卡六层双表  /  360 步里，loss 的差距有没有越拉越大？", size=19, weight="bold")
    fig.text(.075, .907, "同一步各组读相同的 PTB 文本，下一步换新文本。各次训练独立启动；两次 Triton 训练使用不同的四卡组。", color="#435875")
    x = list(range(1, 361))
    teal, blue, amber = "#008273", "#2859a8", "#ae5922"
    for ax in axes:
        ax.grid(axis="y", color="#e3e9ee", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlim(0, 361)
    for data, color, caption in ((ds, "#748295", "DeepSeek 版本"), (ac, blue, "双融合 · Ascend C"),
                                 (tr, teal, "双融合 · Triton")):
        axes[0].plot(x, losses(data), color=color, label=caption, lw=1.3)
    axes[0].set_title("训练 loss  /  三条曲线大部分重合", loc="left", color="#183751")
    axes[0].legend(loc="upper right", ncol=3, frameon=False)
    delta = differences(tr, ds)
    axes[1].plot(x, delta, lw=.85, color=teal)
    k = delta.index(max(delta))
    axes[1].scatter([k+1], [delta[k]], s=22, color=teal)
    axes[1].annotate(f"第 {k+1} 步：{delta[k]:.5f}", (k+1, delta[k]), (k+32, .028), color=teal,
                     arrowprops={"arrowstyle": "-", "color": teal})
    axes[1].set_ylim(0, .033)
    axes[1].set_title("逐步绝对差  /  双融合 · Triton 与 DeepSeek 版本", loc="left", color="#183751")
    for left, right, caption, color in ((tr, ds, "Triton 与 DeepSeek", teal), (ac, ds, "Ascend C 与 DeepSeek", blue),
                                        (tr, repeat, "两次 Triton", amber)):
        values = differences(left, right)
        axes[2].plot(range(10, 361, 10), [mean(values[i:i+10]) for i in range(0, 360, 10)], ".-",
                     color=color, lw=1.7, label=caption)
    axes[2].set_title("每 10 步平均绝对差  /  包括同一版本的复跑波动", loc="left", color="#183751")
    axes[2].legend(ncol=3, frameon=False, loc="upper right", fontsize=10)
    axes[2].set_ylim(bottom=0, top=.018)
    axes[2].set_xticks([1, 45, 90, 135, 180, 225, 270, 315, 360])
    axes[2].set_xlabel("训练步")
    fig.savefig(root / "loss.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", help="Path to a CJK font")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    plot(args.root, args.font)
