"""Regenerate the two presentation figures after benchmark_sequence.py."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import fontManager
import pandas as pd
import numpy as np

root = Path(__file__).parent / "results" / "sequence"
fonts = {f.name for f in fontManager.ttflist}
font = next(
    f
    for f in [
        "Microsoft YaHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "Hiragino Sans GB",
        "SimHei",
        "Source Han Sans SC",
    ]
    if f in fonts
)
ink, teal, orange, slate = "#172f46", "#007b76", "#bd561a", "#526b80"
mpl.rcParams.update(
    {
        "font.family": font,
        "text.color": ink,
        "axes.unicode_minus": False,
        "font.size": 12,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)
fig = plt.figure(figsize=(12, 5.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 12), ylim=(0, 5.6))
ax.axis("off")
ax.text(0.35, 5.05, "七天历史如何参与次日功率预测？", size=20, weight="bold")


def box(x, y, w, h, title, sub, color=ink):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            fc=color + "0D",
            ec=color,
            lw=1.25,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.66,
        title,
        color=color,
        weight="bold",
        ha="center",
        va="center",
        size=13,
    )
    ax.text(
        x + w / 2, y + h * 0.29, sub, color=color, ha="center", va="center", size=10.5
    )


def arrow(x, y, u, v):
    ax.annotate(
        "",
        xy=(u, v),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=slate, lw=1.6, mutation_scale=14),
    )


box(0.4, 3.12, 2.25, 1.1, "历史观测与预报", "过去 7 天 · 672 点", teal)
box(3.14, 3.12, 2.22, 1.1, "按日提取特征", "7 天 × 8 维", teal)
box(5.87, 3.12, 2.23, 1.1, "S1   单层 GRU", "末状态 8 维", teal)
arrow(2.69, 3.67, 3.1, 3.67)
arrow(5.4, 3.67, 5.83, 3.67)
box(0.4, 1.19, 2.25, 1.1, "次日气象预报", "未来 24 小时 · 96 点")
box(3.14, 1.19, 2.22, 1.1, "预报与时刻特征", "96 点 × 8 维")
arrow(2.69, 1.74, 3.1, 1.74)
box(5.87, 1.19, 2.23, 1.1, "逐时点拼接", "96 点 × 16 维")
arrow(5.4, 1.74, 5.83, 1.74)
arrow(6.985, 3.08, 6.985, 2.33)
ax.text(7.14, 2.65, "复制到 96 点", va="center", size=10, color=teal)
box(8.94, 1.19, 2.65, 1.1, "共享 MLP", "16 → 32 → 16 → 1")
arrow(8.14, 1.74, 8.9, 1.74)
box(8.94, 3.12, 2.65, 1.1, "次日功率 · 96 点", "残差校正后换算为 MW", orange)
arrow(10.265, 2.33, 10.265, 3.08)
ax.text(
    0.4,
    0.49,
    "历史分支对照      S0  固定零向量          S1  按天顺序编码          S2  七天特征取均值",
    color=slate,
    size=12,
)
fig.savefig(root / "structure.png", dpi=180)
plt.close(fig)

r = pd.read_csv(root / "rolling.csv").iloc[:4]
fig, ax = plt.subplots(figsize=(11, 5.2))
fig.subplots_adjust(left=0.14, right=0.94, bottom=0.18, top=0.73)
fig.text(
    0.055, 0.875, "加入 GRU 后，前两折误差下降，后两折略有上升", size=19, weight="bold"
)
fig.text(
    0.055, 0.79, "四折滚动验证   /   nMAE 差值（百分点）   /   随机种子 42", color=slate
)
y = np.arange(4)
for j, (ref, c) in enumerate([("S0", teal), ("S2", "#7052ac")]):
    v = r.S1 - r[ref]
    bars = ax.barh(y + (j - 0.5) * 0.33, v, height=0.27, color=c, label="S1 - " + ref)
    ax.bar_label(bars, fmt="%+.4f", padding=5, fontsize=11)
ax.set_yticks(y, ["4–5 月", "6–7 月", "8–9 月", "10–11 月"])
ax.invert_yaxis()
ax.set_xlim(-0.122, 0.068)
ax.axvline(0, color=ink, lw=1)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=7)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e4eaee")
ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.16))
fig.text(0.60, 0.052, "负值表示 GRU 的预测误差更低", color=slate)
fig.savefig(root / "fold_delta.png", dpi=180)
