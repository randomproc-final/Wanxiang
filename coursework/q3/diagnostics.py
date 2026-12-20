"""Post-hoc analysis only. No label created here is used for model selection or prediction."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from evaluate import OUT, load_data
from state_model import _summary, _array


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out
    data=load_data(args.data)
    actual=data[(data.time>="2025-04-01")&(data.time<"2025-11-30")]
    _,label,k,_,_=_summary(_array(actual,"lmd_ghi"),_array(actual,"lmd_temp"))
    target=actual.iloc[::96][["site","time"]].rename(columns={"time":"day"})
    target["realized_proxy"]=label
    target["realized_k"]=k
    scores=pd.read_csv(out/"days.csv",parse_dates=["day"],dtype={"fold":str})
    rolling=scores[scores.fold!="public"]
    r=rolling.merge(target,on=["site","day"],validate="one_to_one")
    if len(r)!=729:
        raise ValueError("Daily key mismatch")
    r["event"]=np.where(r.previous!=r.realized_proxy,"changed","same")
    r["delta_pp"]=r.Markov-r.NoHistory
    # These are conditional case averages, not the overall three-station metric.
    by_event=r.groupby(["event"]).agg(cases=("site","size"), mean_delta=("delta_pp","mean"),
                        Markov=("Markov","mean"),NoHistory=("NoHistory","mean"),
                        wins=("delta_pp",lambda a: (a<0).sum())).reset_index()
    by_event.to_csv(out/"by_event.csv",index=False)
    r.groupby(["regime","event"]).agg(cases=("site","size"),mean_delta=("delta_pp","mean"),
                 Markov=("Markov","mean"),NoHistory=("NoHistory","mean")).to_csv(out/"by_shift.csv")
    r[["case_id","site","day","previous","realized_proxy","realized_k","event","delta_pp"]].to_csv(
        out/"posthoc.csv",index=False)
    pts=pd.read_csv(out/"rolling_all.csv.gz")
    cols=["Pair","S1","Markov","Ridge"]
    residual=pts[cols].sub(pts.truth_mw,axis=0).div(pts.capacity_mw,axis=0)
    residual[pts.truth_mw>0].corr().to_csv(out/"corr_positive_power.csv")
    # Largest loss vs no-history control, then the very next day at the same site.
    fail=r.loc[r.delta_pp.idxmax()]
    both=r[(r.site==fail.site)&(r.day.between(fail.day,fail.day+pd.Timedelta(days=1)))]
    both.to_csv(out/"example_days.csv",index=False)
    pts[pts.case_id.isin(both.case_id)][["site","case_id","time","truth_mw","NoHistory",
           "Markov","Pair","S1"]].to_csv(out/"example_points.csv",index=False)
    print(by_event.to_string(index=False))
    print(both[["case_id","day","event","Markov","NoHistory","delta_pp"]].to_string(index=False))


if __name__=="__main__":
    main()
