"""Run from coursework/q3. See FUSION.md for data, peer predictions and commands."""
from __future__ import annotations
import argparse
import io
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ensemble import combinations, PAIRS, SHIFT_LIMIT
import state_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "fusion"
PEERS = {"Pair": ("tree", "ecebf5fa9eb66d123248e927f309d256ffb48a11"),
         "S1": ("sequence", "2c12694713edda880be87a2c20e9fc7a64b4e1e0")}
KEYS = ["fold", "site", "case_id", "time"]
FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
FOLDS = ("0401", "0601", "0801", "1001")
BASE = ["Naive", "Ridge", "Pair", "S1", "Physical", "Bias1", "NoHistory",
        "Week", "NoDetail", "Markov", "Adaptive"]
MODELS = BASE + [pair+"_"+variant for pair in PAIRS for variant in ("equal","fixed","gate")]


def load_data(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            data = pd.read_csv(io.BytesIO(z.read("train.csv")), parse_dates=["time"])
    else:
        data = pd.read_csv(path, parse_dates=["time"])
    data = data.sort_values(["site", "time"]).reset_index(drop=True)
    expected = pd.date_range("2025-01-01", periods=365*96, freq="15min")
    if set(data.site) != set("ABC") or data.isna().any().any():
        raise ValueError("Missing values or unexpected sites")
    for site, d in data.groupby("site"):
        if (not pd.DatetimeIndex(d.time).equals(expected)
                or d.capacity_mw.nunique() != 1 or d.capacity_mw.iloc[0] <= 0
                or not np.isfinite(d.drop(columns=["time","site"])).all().all()):
            raise ValueError(f"Bad time grid, capacity or non-finite value at {site}")
    return data


def audit(data):
    rows = []
    for site, d in data[data.time < "2025-11-30"].groupby("site"):
        g, r = [d[col].to_numpy().reshape(-1,96).sum(1)/4000
                for col in ("nwp_ghi","lmd_ghi")]
        def lag1(x):
            return np.corrcoef(x[1:], x[:-1])[0,1]
        rows.append(dict(site=site, capacity_mw=d.capacity_mw.iloc[0], points=len(d),
                         zero_ghi_positive_power=((d.nwp_ghi <= 0) & (d.power_mw > 0)).sum(),
                         actual_ghi_lag1=lag1(r), ghi_error_lag1=lag1(r-g),
                         forecast_ghi_lag1=lag1(g), mean_abs_energy_error_kwh_m2=np.mean(abs(r-g))))
    return pd.DataFrame(rows)


def read_peer(name, public, directory=None):
    sub, rev = PEERS[name]
    file = (""
            if public else "rolling_") + name + ".csv"
    path = Path(directory or ROOT/"results") / sub / file
    if path.is_file():
        raw = path.read_bytes()
    elif directory is None:
        # Use the two pinned team snapshots without checking out or modifying their branches.
        raw = subprocess.check_output(["git","-C",str(ROOT),"show",
                                       f"{rev}:coursework/q3/results/{sub}/{file}"])
    else:
        raise FileNotFoundError(path)
    frame = pd.read_csv(io.BytesIO(raw), dtype={"fold":str}, parse_dates=["time"])
    if public:
        frame["fold"] = "public"
    return frame[KEYS+["truth_mw","prediction_mw"]]


def attach(frame, other, name):
    other = other.rename(columns={"prediction_mw":name, "truth_mw":"peer_truth"})
    joint = frame.merge(other, on=KEYS, how="outer", indicator=True, validate="one_to_one")
    if len(joint) != len(frame) or not joint._merge.eq("both").all():
        raise ValueError(f"{name} rows or keys differ")
    if not np.allclose(joint.truth_mw, joint.peer_truth, rtol=0., atol=1.e-10):
        raise ValueError(f"{name} truth mismatch")
    if not np.isfinite(joint[name]).all():
        raise ValueError(f"{name} non-finite predictions")
    return joint.drop(columns=["peer_truth", "_merge"])


def windows(data, public):
    if public:
        yield "public", pd.Timestamp("2025-11-30"), pd.date_range("2025-12-07",periods=4,freq="8D")
    else:
        starts = [pd.Timestamp("2025"+m) for m in FOLDS]+[pd.Timestamp("2025-11-30")]
        for name, a, b in zip(FOLDS, starts, starts[1:]):
            yield name, a, pd.date_range(a,b,inclusive="left")


def cases(d, dates, public):
    for i, date in enumerate(dates,1):
        start = (date-d.time.iloc[0]).days*96
        past, label = d.iloc[start-672:start], d.iloc[start:start+96]
        if past.time.max() >= date or label.time.iloc[0]!=date:
            raise ValueError("Invalid sample boundary")
        cid = d.site.iloc[0]+(f"{i:02d}" if public else date.strftime("%m%d"))
        yield cid, past, label[FORECAST].copy(), label.power_mw.to_numpy()


def run(data, public=False):
    rows, priors = [], []
    for fold, cutoff, dates in windows(data, public):
        train = data[data.time < cutoff]
        fitted = state_model.fit(train)
        for site, d in data.groupby("site"):
            h = train[train.site==site]
            x = h.nwp_ghi.to_numpy()/1000
            y = (h.power_mw/h.capacity_mw).to_numpy()
            coef = (x@y)/(x@x+1.)
            for i, trans in enumerate(fitted["transitions"][site]):
                priors.append([fold,site,i,*trans])
            for cid, past, fc, truth in cases(d, dates, public):
                values, meta = state_model.predict_variants(fitted,past,fc)
                values["Naive"] = past.power_mw.to_numpy()[-96:]
                values["Ridge"] = np.clip(coef*fc.nwp_ghi.to_numpy()/1000,0,1)*fc.capacity_mw.to_numpy()
                for a in values.values():
                    if a.shape != (96,) or not np.isfinite(a).all():
                        raise ValueError("Invalid prediction")
                rows.append(pd.DataFrame(dict(fold=fold, site=site, case_id=cid, time=fc.time.to_numpy(),
                                              capacity_mw=fc.capacity_mw.to_numpy(), truth_mw=truth,
                                              **meta, **values)))
    return pd.concat(rows,ignore_index=True), priors


def score(table):
    errors = (table[MODELS].sub(table.truth_mw,axis=0).abs()
              .div(table.capacity_mw,axis=0)*100.)
    daily = table[KEYS[:3]].copy()
    daily["day"] = table.time.dt.normalize()
    daily = daily.join(errors).groupby(KEYS[:3]+["day"],as_index=False)[MODELS].mean()
    meta = ["previous","previous_k","forecast_k","estimated_k","shift","p_low","p_variable","p_high","gain"]
    desc = table[KEYS[:3]+meta].drop_duplicates()
    daily = daily.merge(desc, on=KEYS[:3], validate="one_to_one").sort_values(["day","site"])
    daily["regime"] = np.where(daily["shift"]<SHIFT_LIMIT, "small", "large")
    return daily


def summary(days):
    # Separate scopes prevent comparing forward-calibrated predictions on a shorter period.
    rolling = days[days.fold != "public"]
    forward = rolling[rolling.fold != "0401"]
    groups = dict(rolling=rolling, dev=rolling[rolling.fold!="1001"], forward=forward)
    groups.update({f:days[days.fold==f] for f in (*FOLDS, "public")})
    for s in "ABC":
        groups["rolling_"+s] = rolling[rolling.site==s]
        groups["public_"+s] = days[(days.site==s)&(days.fold=="public")]
    for zone in ["small","large"]:
        groups["forward_"+zone] = forward[forward.regime==zone]
    rows = []
    for subset, part in groups.items():
        if part.empty:
            continue
        for model in MODELS:
            if part[model].isna().any():
                continue
            # A subset of days may have unequal counts by site.
            value = part.groupby("site")[model].mean().mean()
            rows.append(dict(subset=subset,model=model,n_cases=len(part),n_points=96*len(part),nmae_pct=value))
    return pd.DataFrame(rows)


def paired(days):
    rng = np.random.default_rng(42)
    out = []
    for subset, selection in (("rolling",FOLDS),("forward",FOLDS[1:]),("1001",["1001"])):
        sub=days[days.fold.isin(selection)]
        for a,b in [("Markov",v) for v in ("Ridge","Pair","S1","NoHistory","Week","NoDetail","Adaptive")]+[
                ("TS_equal","Pair"),("TS_fixed","Pair"),("TS_gate","Pair"),
                ("MT_fixed","Markov"),("MT_gate","Markov"),("MT_gate","MT_fixed")]:
            if sub[[a,b]].isna().any().any():
                continue
            diff=(sub[a]-sub[b]).groupby(sub.day).mean().to_numpy()
            for block in (7,14,28):
                n=len(diff)
                starts=rng.integers(n,size=(5000,(n+block-1)//block,1))
                indices=((starts+np.arange(block))%n).reshape(5000,-1)[:,:n]
                lo,hi=np.percentile(diff[indices].mean(1),[2.5,97.5])
                out.append(dict(subset=subset,method=a,reference=b,days=n,days_better=(diff<0).sum(),
                                block=block,delta_pp=diff.mean(),low_pp=lo,high_pp=hi))
    return pd.DataFrame(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path,help="Student ZIP or train.csv")
    parser.add_argument("--peers",type=Path,help="Directory with tree/ and sequence/ prediction tables")
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--public",action="store_true",help="Include the fixed check after development")
    args=parser.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    data=load_data(args.data)
    tables, trans = [], []
    for public in ([False, True] if args.public else [False]):
        table, prior = run(data,public)
        trans.extend(prior)
        for name in PEERS:
            table=attach(table, read_peer(name,public,args.peers),name)
        if len(table)!=(1152 if public else 69984):
            raise ValueError("Incomplete validation")
        tables.append(table)
    combined=pd.concat(tables,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    weights=combinations(combined)
    days=score(combined)
    scores=summary(days)
    for name,frame in dict(data_audit=audit(data),weights=weights,days=days,summary=scores,
                           paired=paired(days),transitions=pd.DataFrame(trans,columns=["fold","site","prev","low","variable","high"])).items():
        frame.to_csv(out/(name+".csv"),index=False,float_format="%.10f")
    for public in ([False,True] if args.public else [False]):
        rows=combined[combined.fold.eq("public")==public]
        label="public" if public else "rolling"
        rows[KEYS+["capacity_mw","truth_mw"]+MODELS].to_csv(out/(label+"_all.csv.gz"),
            compression={"method":"gzip","mtime":0},index=False,float_format="%.10f")
        rows[KEYS+["truth_mw","Markov"]].rename(columns={"Markov":"prediction_mw"}).to_csv(
            out/("Markov.csv" if public else "rolling_Markov.csv"), index=False)
    print(scores.pivot(index="model",columns="subset",values="nmae_pct")
           .reindex(index=MODELS,columns=["rolling","dev","forward",*FOLDS,"public"]).round(5).to_string())
    print(weights.to_string(index=False))


if __name__=="__main__":
    main()
