"""Run expanding-window evaluation and the student driver's 12 held-out cases."""

import argparse
from pathlib import Path
import pandas as pd
import torch
from sequence_model import fit, predict, SEED

DATES = pd.to_datetime(
    ["2025-04-01", "2025-06-01", "2025-08-01", "2025-10-01", "2025-11-30"]
)
MODELS = ["S0", "S1", "S2"]
PUBLIC = pd.to_datetime(["2025-12-07", "2025-12-15", "2025-12-23", "2025-12-31"])
FIELDS = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]


def run(data, start, days, seed):
    train = data[data.time < start]
    nets = {m: fit(train, m, seed) for m in MODELS}
    rows = []
    for site, d in data.groupby("site"):
        a = train[train.site == site]
        g = a.nwp_ghi.to_numpy() / 1000
        coef = g @ (a.power_mw / a.capacity_mw).to_numpy() / (g @ g + 1)
        for j, day in enumerate(days):
            i = d.time.searchsorted(day)
            hist = d.iloc[i - 672 : i]
            future = d.iloc[i : i + 96]
            fc = future[FIELDS]
            assert hist.time.max() < day and fc.time.iloc[0] == day
            r = fc[["site", "time", "capacity_mw"]].copy()
            r["case_id"] = site + (
                f"{j + 1:02d}" if start == DATES[-1] else day.strftime("%m%d")
            )
            r["fold"] = start.strftime("%m%d")
            r["truth_mw"] = future.power_mw
            r["Naive"] = hist.power_mw.to_numpy()[-96:]
            r["Ridge"] = (coef * fc.nwp_ghi / 1000).clip(0, 1) * fc.capacity_mw
            for m, net in nets.items():
                r[m] = predict(net, hist, fc)
            rows.append(r)
    frame = pd.concat(rows, ignore_index=True)
    print(seed, start.date(), len(frame), flush=True)
    return frame


def save(r, out, public):
    prefix = "public" if public else "rolling"
    assert (
        len(r) == (1152 if public else 69984)
        and not r.duplicated(["site", "time"]).any()
    )
    keys = ["site", "case_id", "time", "truth_mw"]
    names = ["Naive", "Ridge"] + MODELS
    for m in MODELS:
        path = out / (("" if public else "rolling_") + m + ".csv")
        cols = keys if public else ["fold"] + keys
        r[cols].assign(prediction_mw=r[m]).sort_values(["site", "time"]).to_csv(
            path, index=False, lineterminator="\n"
        )
    err = r[names].sub(r.truth_mw, axis=0).abs().div(r.capacity_mw, axis=0) * 100
    day = (
        r[["fold", "site", "case_id"]]
        .join(err)
        .groupby(["fold", "site", "case_id"])
        .mean()
        .reset_index()
    )
    day["S1_minus_S0"] = day.S1 - day.S0
    day["S1_minus_S2"] = day.S1 - day.S2
    day.to_csv(out / f"{prefix}_days.csv", index=False, lineterminator="\n")
    metrics = names + ["S1_minus_S0", "S1_minus_S2"]
    bysite = day.groupby("site")[metrics].mean()
    tab = pd.concat([day.groupby("fold")[metrics].mean(), bysite])
    tab.loc["mean"] = bysite.mean()
    tab.to_csv(out / f"{prefix}.csv", index_label="group", lineterminator="\n")
    print(tab.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "results" / "sequence"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = pd.read_csv(args.train, parse_dates=["time"]).sort_values(["site", "time"])
    assert not data.isna().any().any()
    for _, d in data.groupby("site"):
        assert d.time.tolist() == list(
            pd.date_range("2025-01-01", periods=365 * 96, freq="15min")
        )
        assert d.capacity_mw.nunique() == 1 and d.capacity_mw.iloc[0] > 0
    args.out.mkdir(exist_ok=True, parents=True)
    if args.public:
        result = run(data, DATES[-1], PUBLIC, args.seed)
    else:
        result = pd.concat(
            [
                run(data, a, pd.date_range(a, b, inclusive="left"), args.seed)
                for a, b in zip(DATES, DATES[1:])
            ],
            ignore_index=True,
        )
    save(result, args.out, args.public)


if __name__ == "__main__":
    main()
