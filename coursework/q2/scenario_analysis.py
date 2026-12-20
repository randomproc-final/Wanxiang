"""PVOD Q2: compare fixed predictions in retrospective irradiance scenarios."""

import argparse
from io import BytesIO
from pathlib import Path
import subprocess

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = ["SeasonalNaive", "AutoRidge", "AutoRandomForest"]
GROUPS = ["相对稳定", "变化较大"]
COLORS = ["#c56817", "#007b76", "#7052ac"]
INK = "#172f46"


def load(ref):
    def read(name):
        if ref:
            raw = subprocess.check_output(
                ["git", "show", f"{ref}:coursework/q1/{name}.csv"], cwd=HERE
            )
            return pd.read_csv(BytesIO(raw))
        return pd.read_csv(HERE.parent / "q1" / f"{name}.csv")

    d = read("aligned").sort_values(["origin", "lead"]).reset_index(drop=True)
    train = read("train_weather").train_ghi_mad
    for key in ["origin", "ds"]:
        d[key] = pd.to_datetime(d[key], errors="raise")
    if not (np.isfinite(train).all() and len(train) and (train >= 0).all()):
        raise ValueError("Invalid training statistics")
    if not np.isfinite(d[MODELS + ["truth", "ghi", "ghi_lag96"]]).all().all():
        raise ValueError("Incomplete predictions or observations")
    if (
        d.origin.nunique() != 32
        or len(d) != 32 * 96
        or not d.groupby("origin").size().eq(96).all()
        or not np.array_equal(d.lead, np.tile(np.arange(1, 97), 32))
        or not (d.ds == d.origin + pd.to_timedelta(d.lead * 15, unit="min")).all()
        or not d.ds.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    ):
        raise ValueError("Expected 32 consecutive, non-overlapping 96-step windows")
    np.testing.assert_allclose(d.ghi_lag96.iloc[96:], d.ghi.iloc[:-96])
    np.testing.assert_allclose(d.SeasonalNaive.iloc[96:], d.truth.iloc[:-96])
    return d, train


def windows(d):
    w = d.groupby("origin").ds.agg(start="min", end="max")
    w["ghi_mad"] = (d.ghi - d.ghi_lag96).abs().groupby(d.origin).mean()
    err = d[MODELS].sub(d.truth, axis=0)
    mae = err.abs().groupby(d.origin).mean()
    w["mean_mae"] = mae.mean(axis=1)
    w["best_mae_model"] = mae.idxmin(axis=1)
    for suffix, values in [
        ("mae", mae),
        ("rmse", np.sqrt(err.pow(2).groupby(d.origin).mean())),
        ("bias", err.groupby(d.origin).mean()),
    ]:
        w = w.join(values.add_suffix("_" + suffix))
    return w


def compare(d, w, threshold):
    labels = pd.Series(np.where(w.ghi_mad <= threshold, *GROUPS), index=w.index)
    rows = []
    for label in GROUPS:
        subset = w[labels == label]
        if subset.empty:
            raise ValueError(f"Empty scenario at {threshold}")
        s = d[d.origin.isin(subset.index)]
        errors = s[MODELS].sub(s.truth, axis=0)
        for m in MODELS:
            e = errors[m]
            rows.append(
                dict(
                    threshold=threshold,
                    scenario=label,
                    windows=len(subset),
                    points=len(s),
                    model=m,
                    mae=e.abs().mean(),
                    rmse=np.sqrt(e.pow(2).mean()),
                    bias=e.mean(),
                    mae_wins=int(subset.best_mae_model.eq(m).sum()),
                )
            )
    return labels, pd.DataFrame(rows)


def setup():
    fonts = {f.name for f in fontManager.ttflist}
    for name in [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "Hiragino Sans GB",
        "SimHei",
        "Source Han Sans SC",
    ]:
        if name in fonts:
            break
    else:
        raise RuntimeError("Install a Chinese font listed in README.md")
    mpl.rcParams.update(
        {
            "font.family": name,
            "font.size": 12,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#ced7df",
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.axisbelow": True,
            "ytick.major.size": 0,
            "xtick.major.size": 0,
            "grid.color": "#e1e8ed",
        }
    )


def comparison(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.71, wspace=0.2)
    fig.text(0.04, 0.90, "不同辐照度变化程度下的功率预测误差", size=20, weight="bold")
    counts = table.drop_duplicates("scenario").windows.tolist()
    for ax, key in zip(axes, ["mae", "rmse"]):
        ax.set_title(key.upper(), loc="left", weight="bold", pad=9)
        ax.grid(axis="y")
        for j, m in enumerate(MODELS):
            vals = table.loc[table.model == m, key]
            bars = ax.bar(
                np.arange(2) + (j - 1) * 0.255,
                vals,
                width=0.225,
                color=COLORS[j],
                label=m,
            )
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
        ax.set_ylim(0, table[key].max() * 1.23)
        ax.set_xticks([0, 1], [f"{g}（{n} 个窗口）" for g, n in zip(GROUPS, counts)])
        ax.tick_params(axis="x", pad=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.03, 0.87),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.04,
        0.035,
        "PVOD  /  station00     每个窗口 96 点，按场景汇总全部时点。两图纵轴刻度不同，沿用原表功率单位。",
        size=10,
        color="#506577",
    )
    fig.savefig(out / "scenario_comparison.png", dpi=190)
    plt.close(fig)


def example(s, out):
    fig, (a, b) = plt.subplots(
        2, 1, sharex=True, figsize=(12, 7), height_ratios=[1.4, 1]
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.81, bottom=0.15, hspace=0.31)
    fig.text(0.04, 0.915, "三种方法平均绝对误差最大的预测窗口", size=19, weight="bold")
    fig.text(
        0.04,
        0.86,
        f"起报时间  {s.origin.iloc[0]:%Y-%m-%d %H:%M}     /     预测区间  {s.ds.iloc[0]:%m-%d %H:%M} 至 {s.ds.iloc[-1]:%m-%d %H:%M}",
        color="#506577",
    )
    x = np.arange(len(s))
    a.plot(x, s.truth, label="实测功率", color=INK, lw=2.8)
    for m, c, style in zip(MODELS, COLORS, ["--", "-", ":"]):
        a.plot(x, s[m], label=m, color=c, ls=style, lw=2.3)
    b.plot(x, s.ghi, label="当日实测", color=INK, lw=2.4)
    b.plot(x, s.ghi_lag96, label="前一日同刻", color=COLORS[0], lw=2.1, ls="--")
    i = int(np.argmax(np.abs(s.ghi - s.ghi_lag96).to_numpy()))
    for ax, title, keys in [
        (a, "功率", ["truth", *MODELS]),
        (b, "总辐照度", ["ghi", "ghi_lag96"]),
    ]:
        ax.grid(axis="y")
        ax.set_ylabel(title, labelpad=12)
        ax.set_xlim(0, 95)
        ax.set_ylim(top=s[keys].to_numpy().max() * 1.24)
        ax.axvline(i, ymax=0.85, color="#64778a", alpha=0.7, ls="--")
        ax.legend(loc="upper left", ncol=len(keys), frameon=False, fontsize=11)
    b.text(
        i + 1,
        s.ghi.max() * 1.08,
        s.ds.iloc[i].strftime("%H:%M") + "  辐照度差值最大",
        size=10,
    )
    ticks = list(range(1, 95, 12)) + [95]
    b.set_xticks(ticks, s.ds.iloc[ticks].dt.strftime("%H:%M"))
    b.tick_params(axis="x", pad=8)
    fig.text(
        0.04,
        0.034,
        "原始时间戳和原表单位。昨日同刻预测与随机森林预测在部分时段重合。",
        size=10,
        color="#506577",
    )
    fig.savefig(out / "error_case.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q1-ref", help="Read Q1 CSVs from this local Git revision")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    d, train = load(args.q1_ref)
    w = windows(d)
    w["scenario"], table = compare(d, w, train.median())
    case = d[d.origin == w.mean_mae.idxmax()].copy()
    sensitivity = pd.concat(
        [
            compare(d, w, train.quantile(q))[1].assign(quantile=q)
            for q in [0.25, 0.5, 0.75]
        ],
        ignore_index=True,
    )
    setup()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in [
        ("window_metrics", w.reset_index()),
        ("scenario_metrics", table),
        ("threshold_sensitivity", sensitivity),
        ("error_case", case),
    ]:
        frame.to_csv(
            out / f"{name}.csv", index=False, lineterminator="\n", encoding="utf-8-sig"
        )
    comparison(table, out)
    example(case, out)
    print(table.to_string(index=False))
    print(w.loc[case.origin.iloc[0]])
    print(case.loc[(case.ghi - case.ghi_lag96).abs().idxmax()])


if __name__ == "__main__":
    main()
