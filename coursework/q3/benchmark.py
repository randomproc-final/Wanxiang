"""Expanding training window, daily forecasts. Public dates reserved for replay."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from features import design
from tree_model import estimate, fit, predict

out = Path("results/tree")
out.mkdir(exist_ok=True, parents=True)
data = pd.read_csv(sys.argv[1], parse_dates=["time"]).sort_values(["site", "time"])
assert not data.isna().any().any()
for s, d in data.groupby("site"):
    assert (
        len(d) == 365 * 96 and (d.time.diff().dropna() == pd.Timedelta("15min")).all()
    )
    assert d.capacity_mw.nunique() == 1 and d.power_mw.between(0, d.capacity_mw).all()
    print(s, len(d), d.capacity_mw.iloc[0], d.power_mw.min(), d.power_mw.max())
dates = pd.to_datetime(
    ["2025-04-01", "2025-06-01", "2025-08-01", "2025-10-01", "2025-11-30"]
)
public = "--public" in sys.argv
rows = []
for start, end in (
    [(dates[-1], pd.Timestamp("2026-01-01"))] if public else itertools.pairwise(dates)
):
    train = data[data.time < start]
    models = {k: fit(train, k) for k in ["T0", "T1", "T2", "T3", "T4", "T5", "T6"]}
    for site, d in data.groupby("site"):
        part = d[(d.time >= start - pd.Timedelta(days=7)) & (d.time < end)]
        x = design(part)
        f = part.iloc[672:]
        cap = f.capacity_mw.to_numpy()
        a = train[train.site == site]
        u = a.nwp_ghi.to_numpy() / 1000
        coef = (u @ (a.power_mw / a.capacity_mw).to_numpy()) / (u @ u + 1)
        r = pd.DataFrame(
            {
                "site": site,
                "fold": start.strftime("%m%d"),
                "time": f.time,
                "truth_mw": f.power_mw,
                "capacity": cap,
                "Naive": part.power_mw.to_numpy()[576:-96],
                "Ridge": (coef * f.nwp_ghi / 1000).clip(0, 1) * cap,
            }
        )
        r["case_id"] = site + r.time.dt.strftime("%m%d")
        for k, m in models.items():
            r[k] = estimate(m, x[k], cap)
        if public:
            r = r[r.time.dt.day.isin([7, 15, 23, 31])].copy()
            r["case_id"] = site + ((r.time.dt.day + 1) // 8).astype(str).str.zfill(2)
            for cid, group in r.groupby("case_id"):
                i = part.time.searchsorted(group.time.min())
                for k, m in models.items():
                    actual = predict(
                        m, part.iloc[i - 672 : i], part.iloc[i : i + 96, :5]
                    )
                    np.testing.assert_allclose(group[k], actual)
        rows.append(r)
    print("completed", start, flush=True)
r = pd.concat(rows, ignore_index=True)
r["Pair"] = (r.T3 + r.T5) / 2
if not public:
    pair = r[["fold", "site", "case_id", "time", "truth_mw", "Pair"]].rename(
        columns={"Pair": "prediction_mw"}
    )
    assert len(pair) == 243 * 3 * 96
    assert not pair.duplicated(["site", "time"]).any()
    assert pair.groupby(["fold", "site", "case_id"]).size().eq(96).all()
    assert np.isfinite(pair[["truth_mw", "prediction_mw"]]).all().all()
    pair.sort_values(["site", "time"]).to_csv(out / "rolling_Pair.csv", index=False)
keys = ["Pair", "Naive", "Ridge", "T0", "T1", "T2", "T3", "T4", "T5", "T6"]
for k in keys:
    r[k + "_err"] = 100 * (r[k] - r.truth_mw).abs() / r.capacity
    if public:
        z = r[["site", "case_id", "time", "truth_mw", k]].rename(
            columns={k: "prediction_mw"}
        )
        z.to_csv(out / (k + ".csv"), index=False)
r["T1_minus_T0"] = r.T1_err - r.T0_err
r["T3_minus_T2"] = r.T3_err - r.T2_err
cols = [k + "_err" for k in keys] + ["T1_minus_T0", "T3_minus_T2"]
daily = r.groupby(["fold", "site", "case_id"])[cols].mean().reset_index()
name = "public" if public else "rolling"
daily.to_csv(out / (name + "_days.csv"), index=False)
tab = pd.concat([daily.groupby(i)[cols].mean() for i in ["fold", "site"]])
tab.loc["mean"] = daily[cols].mean()
print(tab.round(5).to_string())
tab.to_csv(out / (name + ".csv"))
