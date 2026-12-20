from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

root = Path("results/tree")
fonts = {f.name for f in fontManager.ttflist}
font = next(
    (
        f
        for f in ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
        if f in fonts
    ),
    "sans-serif",
)
plt.rcParams.update(
    {
        "font.family": font,
        "axes.unicode_minus": False,
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": "#152e49",
        "axes.labelcolor": "#152e49",
    }
)
fig, ax = plt.subplots(figsize=(11, 5.3), layout="constrained")
r = pd.read_csv(root / "rolling.csv", index_col=0).iloc[:4]
for col, c, label in [
    ("Ridge", "#8999ae", "岭回归"),
    ("T0", "#d98840", "逐点预报 T0"),
    ("Pair", "#007b76", "双树组合"),
]:
    y = r[col + "_err"]
    ax.plot(range(4), y, "o-", lw=3, color=c, label=label, ms=9)
    for i, v in enumerate(y):
        if col != "T0":
            ax.annotate(
                f"{v:.2f}%",
                (i, v),
                xytext=(0, 12 if col == "Ridge" else -21),
                textcoords="offset points",
                ha="center",
                color=c,
            )
ax.set(
    xticks=range(4),
    xticklabels=["4–5 月", "6–7 月", "8–9 月", "10 月至 11 月 29 日"],
    ylim=(1.95, 4.8),
    ylabel="三站等权 nMAE（%）",
)
ax.grid(axis="y", alpha=0.18)
ax.legend(frameon=False, ncol=3, loc="upper right")
fig.savefig(root / "folds.png", dpi=180)
fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
for col, c, label in [("Pair", "#007b76", "双树组合"), ("Ridge", "#d98840", "岭回归")]:
    d = pd.read_csv(root / (col + ".csv")).query("case_id=='C02'").reset_index()
    ax.plot(d.index / 4, d.prediction_mw, lw=2.5, label=label, color=c)
ax.plot(d.index / 4, d.truth_mw, color="#132e49", lw=2.5, label="实测")
ax.set(xlim=(6, 19), xlabel="C 站 12 月 15 日当地时间（时）", ylabel="功率（MW）")
ax.legend(frameon=False, ncol=3)
ax.grid(axis="y", alpha=0.18)
fig.savefig(root / "C02.png", dpi=180)
print(font, d.truth_mw.mean(), d.prediction_mw.mean())
