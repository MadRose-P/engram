"""Draw paired four-card step times and the actual waits for CPU lookup refresh."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from verify_sinkhorn_overlap import verify

ROOT = Path(__file__).parent / "overlap-20261223"


def plot(font):
    font_manager.fontManager.addfont(font)
    mpl.rcParams.update({"font.family": ["DejaVu Sans", font_manager.FontProperties(fname=font).get_name()],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#ccd3d9", "text.color": "#153249",
                         "xtick.color": "#375164", "ytick.color": "#375164", "axes.labelcolor": "#375164"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 4.5), layout="constrained")
    blue, green, orange, gray = "#345a88", "#00796a", "#bd5515", "#6c8091"
    times = verify(ROOT / "refresh4.json")
    labels = [("串行卸载", "serial", gray), ("跨步流水", "across_steps", blue),
              ("反向提前更新", "backward", blue), ("反向提前更新＋后台刷新", "background", green),
              ("双融合·不卸载", "hbm", orange)]
    for i, (label, case, color) in enumerate(labels):
        value = times[case]["mean_ms"]
        left.barh(i, value, height=.56, color=color)
        left.text(value + 15, i, f"{value:,.1f}", va="center", color=color)
    left.set(yticks=range(len(labels)), yticklabels=[x[0] for x in labels], xlim=(0, 1440),
             xlabel="含排空的平均每步时间 (ms)", title="四卡双表，步长 0.00018，连续计时 30 步")
    left.invert_yaxis()
    left.tick_params(axis="y", length=0)
    path = ROOT / "long_live4.json"
    verify(path)
    live = json.loads(path.read_text())
    run = next(r for r in live["runs"] if r["case"] == "background")
    records = list(zip(*(r["records"][live["warmup"]:] for r in run["ranks"]), strict=True))
    steps = [row[0]["step"] for row in records]
    for key, name, color in [("layer4_refresh_ms", "T4 刷新", blue), ("layer1_refresh_ms", "T1 刷新", orange)]:
        right.plot(steps, [max(r[key] for r in row) for row in records], color=color, label=name, lw=1.6)
    waits = [max(r[k] for r in row for k in ("layer1_join_ms", "layer4_join_ms")) for row in records]
    right.plot(steps, waits, lw=2, color=green, label="查表前等刷新")
    right.set(xlim=(steps[0], steps[-1]), ylim=(-4, None), xlabel="训练步", ylabel="逐步取最慢卡 (ms)",
              title="反向提前更新＋后台刷新，四卡，步长 0.00045")
    right.legend(frameon=False, loc="upper left")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is left else "y", color="#e3ebef")
    fig.savefig(ROOT / "overlap.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path)
    plot(parser.parse_args().font)
