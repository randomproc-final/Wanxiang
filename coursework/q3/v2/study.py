"""Run from q3 with python -m v2.study <student.zip or train.csv>."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from evaluate import load_data, windows, cases, KEYS, OUT
import state_model as v1
from . import solution as v
from .diagnose import analyze

HERE = Path(__file__).resolve().parent
RESULT = HERE / "results"
BASE = ["Naive", "Ridge", "Pair", "S1", "TS_equal", "Bias1", "Markov"]
FEATURE_ABLATIONS = {"NoTempDiff": 4, "NoGhiDiff": 5, "NoCurve": 1}
PRIORS = ["Static", "Lag2", "WeekVote", "WeekDecay", "Order2", "V2"]
NAMES = BASE + PRIORS + list(FEATURE_ABLATIONS) + ["Mean", "FixedDetail", "RawScore"]


def states(d):
    return v._summary(v._array(d, "lmd_ghi"), v._array(d, "lmd_temp"))


def second_order(fitted, train):
    tables = {}
    for site, part in train.groupby("site"):
        z = states(part)[1]
        n = np.bincount(9*z[:-2]+3*z[1:-1]+z[2:], minlength=27).reshape(3, 3, 3)
        tables[site] = (n + 20*fitted["transitions"][site])/(n.sum(axis=2, keepdims=True)+20)
    return tables


def variants(fitted, reduced, order2, h, f):
    site = f.site.iloc[0]
    _, z, r, _, _ = states(h)
    mat = fitted["transitions"][site]
    c = v._case(fitted, h, f)
    probs = np.stack([np.linalg.matrix_power(mat, i)[j] for i, j in enumerate(z[::-1], 1)])
    priors = dict(Static=fitted["priors"][site], Lag2=probs[1],
                  WeekVote=mat[z].mean(0), WeekDecay=probs.mean(0),
                  Order2=order2[site][z[-2], z[-1]], V2=probs[0])
    frozen = v._posterior(c)
    vals = dict(Mean=v._forecast(c, frozen, mean=True), FixedDetail=v._forecast(c, frozen, fixed=True))
    meta = dict(previous=int(z[-1]), prior_switch=1.-c["prior"][z[-1]],
                shift=abs(c["k"]-r[-1]), forecast_k=c["k"], previous_k=r[-1],
                temp_diff=v._observables(c["g"], c["t"])[0][0, 4]/30.,
                p_switch=1.-frozen[z[-1]], confidence=frozen.max())

    def add(name, case, prob):
        vals[name] = v._forecast(case, prob)
        for i in range(3):
            meta[name+"_p"+str(i)] = prob[i]
    for name, prior in priors.items():
        add(name, c, v._posterior(c, prior))
    add("RawScore", c, v._posterior(c, tau=1.))
    for name, model in reduced.items():
        c1 = v._case(model, h, f)
        add(name, c1, v._posterior(c1))
    np.testing.assert_allclose(vals["V2"], v.predict(fitted, h, f), atol=1.e-10, rtol=0.)
    return vals, meta


def replay(data, public):
    points, days = [], []
    for fold, cutoff, dates in windows(data, public):
        train = data[data.time < cutoff]
        fitted = v.fit(train)
        order2 = second_order(fitted, train)
        reduced = {name:v._fit(train, [i for i in range(len(v.FEATURES)) if i != col])
                   for name, col in FEATURE_ABLATIONS.items()}
        for site, d in data.groupby("site"):
            for cid, h, f, y in cases(d, dates, public):
                vals, meta = variants(fitted, reduced, order2, h, f)
                date = f.time.iloc[0]
                # Only here are target measurements introduced, for scoring and retrospective strata.
                _, z, r, _, _ = states(d.iloc[(date-d.time.iloc[0]).days*96:][:96])
                days.append(dict(fold=fold, site=site, case_id=cid, date=date, observed=z[0],
                                 actual_k=r[0], switched=int(z[0]!=meta["previous"]), **meta))
                points.append(pd.DataFrame(dict(fold=fold, site=site, case_id=cid, time=f.time.to_numpy(),
                              capacity_mw=f.capacity_mw.to_numpy(), truth_mw=y,
                              daylight=f.nwp_ghi.to_numpy()>0, **vals)))
    old = pd.read_csv(OUT/("public_all.csv.gz" if public else "rolling_all.csv.gz"),
                      dtype={"fold":str}, parse_dates=["time"])
    frame = pd.concat(points, ignore_index=True).merge(
        old[KEYS+["capacity_mw","truth_mw"]+BASE], on=KEYS, how="outer", validate="1:1", suffixes=("", "_v1"))
    assert frame[BASE+["V2","truth_mw"]].notna().all().all() and len(frame)==96*len(days)
    for key in ["truth_mw","capacity_mw"]:
        np.testing.assert_allclose(frame[key], frame.pop(key+"_v1"), atol=1.e-10, rtol=0.)
    assert np.isfinite(frame[NAMES]).all().all()
    return frame, pd.DataFrame(days)


def spacing(data):
    cut = pd.Timestamp("2025-11-30") - pd.Timedelta(days=12*8+7)
    train = data[data.time < cut]
    model, ref = v.fit(train), v1.fit(train)
    rows = []
    for site, d in data.groupby("site"):
        for offset in range(8):
            dates = pd.date_range(cut+pd.Timedelta(days=7+offset), periods=12, freq="8D")
            for cid, h, f, y in cases(d, dates, False):
                assert h.time.min() >= cut
                loss = {name: np.mean(abs(pred-y)/f.capacity_mw.to_numpy())*100.
                        for name,pred in [("V2", v.predict(model,h,f)), ("Markov",v1.predict(ref,h,f))]}
                rows.append(dict(offset=offset, site=site, case_id=cid, **loss))
    s = pd.DataFrame(rows)
    assert s.groupby(["offset", "site"]).size().eq(12).all()
    s.to_csv(RESULT/"offset_days.csv", index=False)
    s.groupby("offset")[["Markov","V2"]].mean().to_csv(RESULT/"offsets.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    RESULT.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    points, days = [pd.concat(a, ignore_index=True) for a in zip(replay(data, False), replay(data, True))]
    points.to_csv(RESULT/"points.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    spacing(data)
    analyze(data, points, days, RESULT, NAMES, PRIORS + list(FEATURE_ABLATIONS) + ["RawScore"])


if __name__ == "__main__":
    main()

