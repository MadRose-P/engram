"""Render the PTB trade-off and arrival diagnostic from the recorded runs."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from summarize_sinkhorn_rfc import placement


def plot(root, font):
    font_manager.fontManager.addfont(font)
    mpl.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()],
                        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                        "axes.edgecolor": "#b8c7d0", "text.color": "#183049", "axes.labelcolor": "#385069",
                        "xtick.color": "#385069", "ytick.color": "#385069"})
    data = placement(json.loads((root / "ptb4.json").read_text()))
    natural, fenced = json.loads((root / "wait4.json").read_text())["runs"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.65), layout="constrained")
    blue, green, orange = "#365a87", "#007e74", "#b55220"
    for ax in (left, right):
        ax.grid(color="#dfe8ed", lw=.8)
        ax.set_axisbelow(True)
    left.set(title="四卡双表训练：显存与时间", xlim=(4, 24), ylim=(740, 1260),
             xlabel="每卡整步张量峰值 (GB)", ylabel="整步时间 (ms)")
    for (label, color), item in zip([("A  官方核·不卸载", blue), ("B  双融合·不卸载", green),
                                    ("C  双融合·卸载", orange)], data.values(), strict=True):
        x, y = item["allocated"], item["step_ms"]["p50"]
        left.vlines(x, y, item["step_ms"]["p95"], color=color, lw=2)
        left.scatter(x, y, color=color, s=80, zorder=3)
        left.annotate(f"{label}\n{x:.2f} GB   {y:.1f} ms", (x, y), textcoords="offset points",
                      xytext=(8, -8) if color == orange else (0, 22),
                      ha="left" if color == orange else "center", color=color)
    left.text(.97, .95, "圆点 P50，竖线至 P95", transform=left.transAxes, ha="right", va="top", color="#526b7f")
    right.set(title="四卡卸载，第二张表：同步前移后等待去了哪里", xlim=(0, 28), ylim=(-1, 28),
              xlabel="估计首次归约前的到达时间差 (ms)", ylabel="最慢卡耗时 (ms)")
    right.plot([0, 28], [0, 28], "--", color="#9babb7", lw=1)
    for run, label, color, marker in [(natural, "自然到达：首次归约", blue, "o"),
                                      (fenced, "先同步：屏障", orange, "^"),
                                      (fenced, "先同步：首次归约", green, "s")]:
        points = []
        for row in run["records"][6:]:
            tables = [rank[1] for rank in row["ranks"]]
            arrivals = [t["start_ns"] / 1e6 + t["h2d_ms"] + t["before_scalar_ms"] for t in tables]
            times = [t["fence_ms"] if marker == "^" else t["sums_ms"][0] for t in tables]
            points.append((max(arrivals) - min(arrivals), max(times)))
        right.scatter(*zip(*points), label=label, color=color, marker=marker, alpha=.8, s=25)
    right.legend(loc="upper left", frameon=False, fontsize=10)
    fig.savefig(root / "review.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path)
    plot(Path(__file__).parent / "rfc-20261223", parser.parse_args().font)
