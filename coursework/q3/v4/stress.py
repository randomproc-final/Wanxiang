"""Post-selection checks. No parameter updates, no change to the selected model."""
import argparse
from itertools import permutations
import numpy as np
import pandas as pd
from evaluate import windows,cases,load_data
from . import solution as v
from .study import OUT, states

ORDERS = np.array([(*perm, 6) for perm in permutations(range(6))])


def order_average(c, score, original):
    """Average loss over all 6! past orders with yesterday and the forecast fixed.

    The uniform mean and variance are invariant to permutation. Only the number
    of switches can change, so one prediction per distinct count is sufficient.
    """
    if not c["opposite"]:
        return original
    history = c["labels"][ORDERS]
    changes = np.count_nonzero(np.diff(history, axis=1), axis=1)
    _, idx, counts = np.unique(changes, return_index=True, return_counts=True)
    total = 0.
    for i, n in zip(idx, counts):
        order = np.r_[ORDERS[i], 7]
        altered = dict(c, labels=history[i], feat=dict(c["feat"], x=c["feat"]["x"][order]))
        shock = v._departure(altered)["shock"]
        total += n * score(v._power(c, v._weights(c, shock)[0]))
    return total / len(ORDERS)


def order_variant(c,kind):
    if not c["opposite"]:
        return v._departure(c)["shock"]
    hist=c["feat"]["x"][:-1,0]
    labels=c["labels"]
    evolution=.5*(hist+c["means"][labels])
    default=v._departure(c)
    if kind=="trend":
        t=np.arange(-3,4)
        slope=t@evolution/(t@t)
        # One-step linear extrapolation from the fitted seven-day line.
        ref=default["ref"]+4*slope
        distance=max(0.,(1.-c["prev"])*(c["mu"]-ref)/default["spread"])
        return 1.-np.exp(-.5*distance**2)
    if kind=="reverse":
        # Preserve yesterday; reverse the six earlier observations together.
        idx=[5,4,3,2,1,0,6,7]
        swapped=dict(c,labels=labels[idx[:-1]],feat=dict(c["feat"],x=c["feat"]["x"][idx]))
        return v._departure(swapped)["shock"]
    raise ValueError(kind)


def run(data):
    out=[]
    for name,cut,dates in windows(data,False):
        model=v.fit(data[data.time<cut])
        for site,part in data.groupby("site"):
            for cid,h,f,y in cases(part,dates,False):
                c=v._case(model,h,f)
                day=(f.time.iloc[0]-part.time.iloc[0]).days
                actual=states(part.iloc[day*96:day*96+96])[0]
                def score(pred):
                    return 100.*np.mean(abs(pred-y)/f.capacity_mw.to_numpy())
                row=dict(fold=name,case_id=cid,jump=int(abs(c["prev"]-actual)==2))
                for key in ["original","trend","reverse"]:
                    shock=v._departure(c)["shock"] if key=="original" else order_variant(c,key)
                    row[key]=score(v._power(c,v._weights(c,shock)[0]))
                row["permuted"] = order_average(c, score, row["original"])
                for places in [2,1]:
                    # Frozen models; quantize all eight NWP curves of this query only.
                    def rounded(frame):
                        return frame.round({"nwp_ghi":places,"nwp_temp":places})
                    hq,fq=rounded(h),rounded(f)
                    x=v._case(model,hq,fq)
                    y3=v.base._forecast(x,x["old"])
                    back="feat" not in x
                    y4=y3 if back else v._power(x,v._weights(x,v._departure(x)["shock"])[0])
                    row.update({f"V3_{places}":score(y3),f"V4_{places}":score(y4),
                                f"fallback_{places}":int(back)})
                out.append(row)
    table=pd.DataFrame(out)
    table.to_csv(OUT/"stress_days.csv",index=False)
    rows=[]
    for label,group in [("all",table),("direct",table[table.jump==1]),
                        ("other_direct",table[(table.jump==1)&(table.case_id!="C0902")])]:
        rows.append(dict(group=label,n=len(group),**group.drop(columns=["fold","case_id","jump"]).mean().to_dict()))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"stress.csv",index=False)
    print(s.round(6).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("data")
    OUT.mkdir(exist_ok=True)
    run(load_data(ap.parse_args().data))
