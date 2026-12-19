"""Verify paired windows and export the aligned hand-off for Q2."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

base = Path(__file__).resolve().parent
project = base.parents[1] / "packages/energy-expert"
sys.path[:0] = [str(project), str(project / "examples")]
from pvod_split_pipeline import load_station

obs = load_station(project / "dataset/PVOD/station00.csv").set_index("ds")
names = ["SeasonalNaive", "AutoRidge", "AutoRandomForest"]
index = ["origin", "ds", "lead"]


def read(k):
    folder = base / f"run{k}"
    meta = json.loads((folder / "selection.json").read_text())
    df = pd.read_csv(
        folder / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"]
    )
    df = df[df.model.isin(names[:k])]
    assert df.groupby(index).y.nunique().eq(1).all()
    assert (df.ds == df.origin + pd.to_timedelta(df.lead * 15, unit="min")).all()
    wide = df.pivot(index=index, columns="model", values="y_pred").reset_index()
    wide = wide.join(df.groupby(index).y.first().rename("truth"), on=index)
    assert len(wide) == 3072 and wide.groupby("origin").size().eq(96).all()
    assert np.isfinite(wide[names[:k] + ["truth"]]).all().all()
    np.testing.assert_allclose(wide.truth, obs.loc[wide.ds, "y"])
    return wide, meta["boundaries"]


two, b = read(2)
wide, b3 = read(3)
assert b == b3
pd.testing.assert_frame_equal(two, wide[two.columns])
wide["ghi"] = obs.loc[wide.ds, "lmd_totalirrad"].to_numpy()
wide["ghi_lag96"] = obs.loc[wide.ds - pd.Timedelta(days=1), "lmd_totalirrad"].to_numpy()
assert wide.notna().all().all()
wide.to_csv(base / "aligned.csv", index=False)
train = obs.loc[: b["train_end"], "lmd_totalirrad"].to_numpy()
days = train[-(len(train) // 96) * 96 :].reshape(-1, 96)
diff = np.abs(np.diff(days, axis=0)).mean(axis=1)
pd.DataFrame({"train_ghi_mad": diff}).to_csv(base / "train_weather.csv", index=False)
print("Training median", np.median(diff))
errors = (two.AutoRidge - two.truth).abs().groupby(two.origin).mean().sort_values()
chosen = errors.index[15]
d = two[two.origin == chosen]
print(chosen, d[["truth", "AutoRidge", "SeasonalNaive"]].max())
fonts = {f.name for f in fontManager.ttflist}
plt.rcParams["font.family"] = next(
    (
        f
        for f in ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
        if f in fonts
    ),
    "sans-serif",
)
fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
for k, label, c in [
    ("SeasonalNaive", "昨日同刻", "#d98840"),
    ("AutoRidge", "AutoRidge", "#007b76"),
    ("truth", "实测", "#142e49"),
]:
    ax.plot(range(96), d[k], label=label, color=c, lw=2.5)
ax.set_xticks(range(0, 96, 12), d.ds.dt.strftime("%H:%M").iloc[::12], fontsize=12)
ax.set_ylabel("功率（原表单位）", fontsize=13)
ax.set_xlabel(
    f"预测窗口   {d.ds.iloc[0]:%Y-%m-%d %H:%M}  —  {d.ds.iloc[-1]:%m-%d %H:%M}",
    fontsize=12,
)
ax.spines[:].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False, fontsize=13, loc="upper left")
fig.savefig(base / "window.png", dpi=180)
