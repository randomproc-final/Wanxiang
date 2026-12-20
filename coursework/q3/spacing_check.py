"""Fixed fit + eight offsets of 12 nonoverlapping 7+1-day blocks per site."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import OUT, load_data, cases
import state_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = load_data(args.data)
    stop = pd.Timestamp("2025-11-30")
    cut = stop - pd.Timedelta(days=12 * 8 + 7)
    train = data[data.time < cut]
    fitted = state_model.fit(train)
    rows = []
    for site, d in data.groupby("site"):
        h = train[train.site == site]
        x = h.nwp_ghi.to_numpy() / 1000
        y = (h.power_mw / h.capacity_mw).to_numpy()
        beta = (x @ y) / (x @ x + 1)
        for offset in range(8):
            dates = pd.date_range(cut + pd.Timedelta(days=7+offset), periods=12, freq="8D")
            assert dates[-1] < stop
            for cid, history, fc, truth in cases(d, dates, False):
                assert history.time.min() >= cut
                values, _ = state_model.predict_variants(fitted, history, fc)
                cap = fc.capacity_mw.to_numpy()
                values["Ridge"] = np.clip(beta * fc.nwp_ghi.to_numpy()/1000, 0, 1) * cap
                values["Naive"] = history.power_mw.to_numpy()[-96:]
                losses = {k: float(np.mean(np.abs(values[k]-truth)/cap)*100)
                          for k in ["Naive","Ridge","NoHistory","Week","Markov"]}
                rows.append(dict(offset=offset,site=site,case_id=cid,
                                 date=fc.time.iloc[0].date(),**losses))
    details = pd.DataFrame(rows)
    assert details.groupby(["offset","site"]).size().eq(12).all()
    scores = details.groupby("offset")[list(losses)].mean()
    scores["delta_vs_ridge_pp"] = scores.Markov - scores.Ridge
    scores["delta_vs_no_history_pp"] = scores.Markov - scores.NoHistory
    details.to_csv(args.out/"offset_days.csv", index=False)
    scores.to_csv(args.out/"offsets.csv")
    print("Train strictly before", cut.date())
    print(scores.round(4).to_string())
    print(scores.mean().round(4).to_string())


if __name__ == "__main__":
    main()
