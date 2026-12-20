"""From q3 use python -m v3.study PATH_TO_STUDENT_ZIP. No network/Git needed."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from evaluate import cases, load_data, windows
from v2 import solution as v2
from . import solution as v

OUT = Path(__file__).resolve().parent/"results"
DEV = ("0401","0601","0801")
METHODS = ("V2","Static","Fixed90","Conflict","Trust","SelfConfidence","NoPriorCheck",
           "BinaryConflict","NoShrink","Narrow","Wide","V3","SwitchCost","Hedge","Guard")


def alternatives(model,h,f):
    c = v._case(model,h,f)
    e = v._evidence(model,c)
    q,prev,top = e["forecast"],int(c["prev"]),e["top"]
    C,R = e["conflict"],e["reliability"]
    loc = c["static"]*e["likelihood"]
    loc /= loc.sum()
    raw = c["prior"]*np.divide(e["local"],model["frequency"],out=np.ones(3),
                               where=model["frequency"]>0.)
    raw /= raw.sum()
    def margin(x):
        return max(0.,2.*x[top]-1.) if e["nearest"]<=3. else 0.
    alphas = dict(V2=1.,Static=0.,Fixed90=.9,Conflict=1.-C,Trust=1.-R,
                  SelfConfidence=1.-C*max(0.,2.*q[top]-1.),
                  NoPriorCheck=1.-C*margin(loc),BinaryConflict=1.-(top!=prev)*R,
                  NoShrink=1.-C*margin(raw),Narrow=v._evidence(model,c,.75)["alpha"],
                  Wide=v._evidence(model,c,1.25)["alpha"],V3=e["alpha"])
    probs = {key:v._adaptive(c,a) for key,a in alphas.items()}
    # Two risk-sensitive comparators. The switch cost is fixed before scoring.
    cost = probs["V3"].copy()
    cost[prev] /= 2.
    probs["SwitchCost"] = cost/cost.sum()
    results = {key:v._forecast(c,p) for key,p in probs.items()}
    # Linear hedge on power only for disagreements about the winning class.
    results["Hedge"] = results["V3"] if top==prev else .75*results["V3"]+.25*results["Static"]
    # Post-hoc stress test only. Midpoint minimizes max distance to two predictions.
    flag = abs(int(top)-prev)==2 and int(probs["V2"].argmax())==prev and R==0.
    results["Guard"] = .5*(results["V3"]+results["Static"]) if flag else results["V3"]
    sensitivity=100.*np.mean(abs(results["V3"]-results["Static"])/c["cap"])
    np.testing.assert_allclose(results["V3"],v.predict(model,h,f),rtol=0.,atol=1.e-10)
    assert set(results)==set(METHODS)
    record = dict(extreme_flag=int(flag),sensitivity=sensitivity,previous=prev,top=top,forecast_k=c["k"],conflict=C,reliability=R,
                  alpha=e["alpha"],n_eff=e["effective"],nearest=e["nearest"],
                  q_top=q[top],q_prev=q[prev],support_top=e["support"][top],
                  prior_switch=1-c["prior"][prev],disagree=int(top!=prev))
    for name,p in probs.items():
        np.testing.assert_allclose(p.sum(),1.,rtol=0.,atol=1.e-10)
        record[name+"_change"] = 1.-p[prev]
        record[name+"_class"] = int(p.argmax())
    for name,p in [("static",q),("analog",e["support"]),("v2",probs["V2"]),("v3",probs["V3"])]:
        for j in range(3):
            record[f"{name}_p{j}"]=p[j]
    return results, record


def actual(part):
    # Calibration labels and retrospective groups are used strictly after prediction.
    return v._summary(v._array(part,"lmd_ghi"),v._array(part,"lmd_temp"))[1]


def replay(data):
    records,points = [],[]
    for public in (False,True):
        for fold,cutoff,dates in windows(data,public):
            train=data[data.time<cutoff]
            model=v.fit(train)
            baseline=v2.fit(train)
            for site,part in data.groupby("site"):
                for cid,h,f,y in cases(part,dates,public):
                    assert h.time.max() < f.time.min() and h.time.nunique()==672
                    pred,meta=alternatives(model,h,f)
                    np.testing.assert_allclose(pred["V2"],v2.predict(baseline,h,f),atol=1.e-10,rtol=0.)
                    cap=f.capacity_mw.to_numpy()
                    assert all(np.isfinite(p).all() and (p>=0).all() and (p<=cap).all()
                               and p.shape==(96,) for p in pred.values())
                    date=f.time.iloc[0]
                    pos=(date-part.time.iloc[0]).days*96
                    obs=int(actual(part.iloc[pos:pos+96])[0])
                    delta=abs(obs-meta["previous"])
                    losses={k:100.*np.mean(abs(p-y)/cap) for k,p in pred.items()}
                    records.append(dict(fold=fold,cutoff=cutoff,site=site,date=date,case_id=cid,
                                        observed=obs,switched=int(delta>0),jump=int(delta==2),
                                        **meta,**losses))
                    points.append(pd.DataFrame(dict(fold=fold,site=site,case_id=cid,time=f.time.to_numpy(),
                                                capacity_mw=cap,truth_mw=y,**pred)))
    cases_df=pd.DataFrame(records)
    assert len(cases_df)==741 and cases_df.case_id.is_unique
    return cases_df,pd.concat(points,ignore_index=True)


def offset_test(data):
    cut=pd.Timestamp("2025-08-19")
    fit=v.fit(data[data.time<cut])
    items=[]
    for site,part in data.groupby("site"):
        for offset in range(8):
            dates=pd.date_range(cut+pd.Timedelta(days=7+offset),periods=12,freq="8D")
            for cid,h,f,y in cases(part,dates,False):
                assert h.time.min()>=cut and f.time.max()<pd.Timestamp("2025-11-30")
                c=v._case(fit,h,f)
                old=v._forecast(c,v._posterior(c))
                new=v.predict(fit,h,f)
                loss=lambda p:float(100*np.mean(abs(p-y)/f.capacity_mw.to_numpy()))
                items.append(dict(offset=offset,site=site,case_id=cid,V2=loss(old),V3=loss(new)))
    frame=pd.DataFrame(items)
    assert frame.groupby(["offset","site"]).size().eq(12).all()
    frame.to_csv(OUT/"offset_days.csv",index=False)
    frame.groupby("offset")[["V2","V3"]].mean().to_csv(OUT/"offsets.csv")


def intervals(r):
    # Same date resampled synchronously for all stations. Recompute subgroup denominators.
    group={"all":np.ones(len(r),bool),"switch":r.switched.eq(1),"stay":r.switched.eq(0),
           "jump":r.jump.eq(1),"other_switch":r.switched.gt(r.jump)}
    rows=[]
    pairs=[("V3","V2"),("V3","Fixed90"),("V3","Conflict"),("V3","Trust"),
           ("V3","BinaryConflict"),("V3","SelfConfidence"),("V3","NoPriorCheck"),
           ("SwitchCost","V2"),("Hedge","V2"),("Guard","V3"),("V3","NoShrink")]
    delta=np.column_stack([(r[a]-r[b]).to_numpy() for a,b in pairs])
    flags=np.column_stack(list(group.values()))
    length=r.date.nunique()
    n=5000
    dayindex=pd.factorize(r.date,sort=True)[0]
    all_days=np.arange(length)
    for block in [7,14]:
        rng=np.random.default_rng(20261219)
        freq=np.zeros((n,length))
        for fold in r.fold.unique():
            ids=np.unique(dayindex[r.fold==fold])
            starts=rng.integers(0,len(ids),(n,(len(ids)+block-1)//block))
            which=(starts[:,:,None]+np.arange(block)).reshape(n,-1)[:,:len(ids)]%len(ids)
            np.add.at(freq,(np.arange(n)[:,None],ids[which]),1.)
        assert (freq.sum(1)==len(all_days)).all()
        for j,label in enumerate(group):
            sel=flags[:,j]
            weights=freq[:,dayindex[sel]]
            den=weights.sum(1)
            valid=den>0
            values=(weights[valid]@delta[sel])/den[valid,None]
            q=np.quantile(values,[.025,.975],axis=0)
            for i,(a,b) in enumerate(pairs):
                rows.append(dict(left=a,right=b,group=label,n_cases=sel.sum(),block=block,
                                 n_draws=valid.sum(),delta=delta[sel,i].mean(),lo=q[0,i],hi=q[1,i]))
    pd.DataFrame(rows).to_csv(OUT/"intervals.csv",index=False)


def analyze(d):
    r=d[d.fold!="public"].copy()
    assert r.site.value_counts().eq(243).all()
    subsets={**{k:d[d.fold==k] for k in d.fold.unique()},"rolling":r,"dev":r[r.fold.isin(DEV)],
             "stay":r[r.switched==0],"switch":r[r.switched==1],
             "jump":r[r.jump==1],"other_switch":r[r.switched>r.jump],
             "conflict":r[r.disagree==1],"active":r[r.alpha<1.]}
    summary=[]
    for k,g in subsets.items():
        for name in METHODS:
            change=g[name]-g.V2
            summary.append(dict(group=k,n=len(g),method=name,nmae=g[name].mean(),
                                delta_pp=change.mean(),p90=g[name].quantile(.9),
                                worst10=g[name].nlargest(int(np.ceil(len(g)*.1))).mean(),
                                better=(change<-1.e-6).sum(),worse=(change>1.e-6).sum()))
    report=pd.DataFrame(summary)
    report.to_csv(OUT/"summary.csv",index=False)
    print(report.pivot(index="method",columns="group",values="nmae").loc[list(METHODS),
          ["rolling","dev","1001","public","switch","stay","jump","other_switch"]].round(5).to_string())
    for col in ["site","fold"]:
        by=r.groupby([col,"switched"])[["V2","V3","alpha"]].mean()
        by.insert(0,"n",r.groupby([col,"switched"]).size())
        by.to_csv(OUT/("by_"+col+".csv"))
    rows=[]
    for name in METHODS:
        if name in ("Hedge","Guard"): continue
        f=r[name+"_change"]
        hit=(f>=.5)&(r.switched==1)
        false=(f>=.5)&(r.switched==0)
        rows.append(dict(model=name,accuracy=(r[name+"_class"]==r.observed).mean(),
                        brier=((f-r.switched)**2).mean(),hit=hit.sum(),false_alarm=false.sum(),
                        missed=r.switched.sum()-hit.sum()))
    pd.DataFrame(rows).to_csv(OUT/"switch.csv",index=False)
    r["correct"]=(r.top==r.observed).astype(int)
    r["change"]=r.V3-r.V2
    c=r[r.disagree==1].copy()
    c["bin"]=pd.cut(c.reliability,[-.01,0,.25,.5,.75,1.])
    c.groupby("bin",observed=True).agg(n=("case_id","size"),correct=("correct","mean"),
        q_top=("q_top","mean"),support=("support_top","mean"),switch_rate=("switched","mean"),
        alpha=("alpha","mean"),v2=("V2","mean"),v3=("V3","mean"),delta=("change","mean")).to_csv(OUT/"credibility.csv")
    c["forecast_confidence"]=pd.cut(c.q_top,[0,.7,.8,.9,1.])
    c["supported"]=c.reliability.gt(0)
    for keys,fn in [(["forecast_confidence","supported"],"by_confidence"),(["supported"],"by_support")]:
        c.groupby(keys,observed=True).agg(n=("correct","size"),hits=("correct","sum"),
              correct=("correct","mean"),q_top=("q_top","mean"),switch=("switched","mean"),
              V2=("V2","mean"),Static=("Static","mean"),V3=("V3","mean"),Conflict=("Conflict","mean")
              ).to_csv(OUT/(fn+".csv"))
    intervals(r)
    # Influence of single days and of the entire class of direct jumps.
    delta=r.groupby("date").change.mean()
    sens=pd.DataFrame({"date":delta.index,"delta_excluding_day":(delta.sum()-delta.to_numpy())/(len(delta)-1)})
    sens.to_csv(OUT/"leave_one_out.csv",index=False)
    r.loc[r.jump==1].to_csv(OUT/"jumps.csv",index=False)
    r.loc[r.extreme_flag==1].to_csv(OUT/"extreme_conflicts.csv",index=False)
    r["abs_delta"]=r.change.abs()
    r.sort_values("abs_delta",ascending=False).head(12).to_csv(OUT/"influential.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data=load_data(args.data)
    d,p=replay(data)
    d.to_csv(OUT/"days.csv",index=False)
    p.to_csv(OUT/"points.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    analyze(d)
    offset_test(data)

