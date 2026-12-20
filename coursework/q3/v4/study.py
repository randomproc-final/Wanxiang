"""Run python -m v4.study PATH_TO_ZIP from coursework/q3."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from evaluate import cases, load_data, windows
from v3 import solution as old
from . import solution as v

OUT=Path(__file__).resolve().parent/"results"
FOLDS=["0401","0601","0801","1001"]
METHODS=["V3","V4","NoWeek","NoClass","NoRestore","HistoryOnly","CurveClassOnly",
         "RestoreOnly","OneDay","ThreeDays","ObsOnly","ForecastOnly","Recent",
         "NoTurns","NoDispersion","NoProtection","NoFilter","RawK","NoLogit"]
GKEYS=["site","case_id","fold"]


def states(d):
    return old._summary(old._array(d,"lmd_ghi"),old._array(d,"lmd_temp"))[1]


def _raw_scores(train):
    """A low-cost historical comparator using the original daily intensity."""
    df=train.sort_values(["site","time"])
    obs=states(df)
    k=old._summary(old._array(df,"nwp_ghi"),old._array(df,"nwp_temp"))[2]
    centers=np.array([k[obs==j].mean() for j in range(3)])
    return centers,max((k-centers[obs]).std(),.01)


def _no_logit(c,model):
    # Refit QDA on untransformed thermal residual summaries.
    f=c["feat"]
    x=_plain_features(f)[-1]
    score=[]
    for center,iv,ld in model:
        delta=x-center
        score.append(-.5*(ld+delta@iv@delta))
    alt=dict(c,ll=np.array(score))
    return old._adaptive(alt,c["evidence"]["alpha"])[1]


def _plain_features(f):
    # Inverse transformation returns the same clipped fraction, before logit.
    raw=1./(1.+np.exp(-f["index"]))
    return np.c_[raw.mean(1)*6,np.diff(raw,axis=1).std(1)*100,f["x"][:,2]]


def _plain_model(train):
    df=train.sort_values(["site","time"])
    f=v._features(old._array(df,"nwp_ghi"),old._array(df,"nwp_temp"))
    x=_plain_features(f)
    z=states(df)
    model=[]
    for j in range(3):
        a=x[(z==j)&f["valid"]]
        m=a.mean(0)
        cov=(a-m).T@(a-m)/len(a)+.05*np.eye(3)
        model.append((m,np.linalg.inv(cov),np.linalg.slogdet(cov)[1]))
    return model


def variants(m,alt,h,f):
    c=v._case(m,h,f)
    if "feat" not in c:
        raise AssertionError("Unsupported curves on course replay")
    full=v._departure(c)
    week=full["shock"]
    old_power=old._forecast(c,c["old"])
    pred=dict(V3=old_power,RestoreOnly=v._power(c,c["old"]))
    probs=dict(V3=c["old"])
    def add(name,shock=week,restore=True,case=c,**kwargs):
        prob,alpha=v._weights(case,shock,**kwargs)
        pred[name]=v._power(case,prob,restore=restore)
        probs[name]=prob
        return alpha
    alpha=add("V4")
    add("NoWeek",0.)
    add("NoClass",blend=0.)
    add("NoRestore",restore=False)
    add("HistoryOnly",blend=0.,restore=False,curve_filter=False)
    add("CurveClassOnly",0.,restore=False)
    for key,kw in [("OneDay",dict(days=1)),("ThreeDays",dict(days=3)),
                   ("ObsOnly",dict(history_mix=1.)),("ForecastOnly",dict(history_mix=0.)),
                   ("Recent",dict(decay=.75)),("NoTurns",dict(turn_penalty=0.)),
                   ("NoDispersion",dict(dispersion=False))]:
        add(key,v._departure(c,**kw)["shock"])
    add("NoProtection",protect=False)
    add("NoFilter",curve_filter=False)
    means,noise=alt[0]
    hist_k=old._summary(old._array(h,"nwp_ghi"),old._array(h,"nwp_temp"))[2]
    simple=dict(c,means=means,noise=noise,mu=c["k"],feat={"x":np.r_[hist_k,c["k"]][:,None]})
    add("RawK",v._departure(simple)["shock"])
    add("NoLogit",case=dict(c,variable=_no_logit(c,alt[1])))
    meta=dict(previous=int(c["prev"]),nwp_winner=c["evidence"]["top"],
              alpha3=c["evidence"]["alpha"],alpha4=alpha,
              extreme_conflict=int(c["opposite"]),previous_pattern="".join(map(str,c["labels"])),
              mu=c["mu"],sigma=c["sigma"],variable=c["variable"],k=c["k"],
              joint_rmse=c["feat"]["rmse"][-1],noon=c["feat"]["noon"][-1],
              length=c["feat"]["length"][-1],**full)
    for j,x in enumerate(c["feat"]["x"][:-1,0]):
        meta["mu_lag"+str(7-j)]=x
    for name in ["V3","V4","NoWeek","OneDay","ThreeDays","NoProtection"]:
        prob=probs[name]
        np.testing.assert_allclose(prob.sum(),1.,rtol=0,atol=1.e-11)
        meta[name+"_class"]=int(prob.argmax())
        meta[name+"_jump"]=float(prob[2-c["prev"]]) if c["prev"]!=1 else 0.
        for j in range(3):
            meta[name+"_p"+str(j)]=prob[j]
    assert set(pred)==set(METHODS)
    feat=pd.DataFrame(dict(index=c["feat"]["index"][-1],envelope=c["feat"]["env"][-1]))
    # With a simple geometry proxy (not the fitted curve), is there already
    # evidence that the two weather forecast increments move together?
    e=c["e"][0]
    ok=(e[1:]>100)&(e[:-1]>100)
    a=np.diff(c["g"][0]/e.clip(1.))[ok]
    b=np.diff((c["t"]-c["t"]@old._PROJECTION)[0])[ok]
    meta.update(n_incr=len(a),sa=a.sum(),sb=b.sum(),saa=a@a,sbb=b@b,sab=a@b)
    return pred,meta,feat


def replay(data):
    days,points,fit_log=[],[],[]
    periods=list(windows(data,False))+list(windows(data,True))
    periods.append(("winter",pd.Timestamp("2025-02-15"),pd.date_range("2025-02-15",periods=45)))
    for fold,cut,dates in periods:
        train=data[data.time<cut]
        m=v.fit(train)
        v3=old.fit(train)
        alt=_raw_scores(train),_plain_model(train)
        fit_log.append(dict(fold=fold,cutoff=cut,valid=m["valid"],size=m["size"],
                            weak=m["means"][0],variable=m["means"][1],strong=m["means"][2],noise=m["noise"]))
        for site,part in data.groupby("site"):
            for cid,h,f,y in cases(part,dates,fold=="public"):
                date=f.time.iloc[0]
                pred,meta,feat=variants(m,alt,h,f)
                np.testing.assert_allclose(pred["V3"],old.predict(v3,h,f),atol=1.e-10,rtol=0)
                np.testing.assert_allclose(pred["V4"],v.predict(m,h,f),atol=1.e-9,rtol=0)
                start=(date-part.time.iloc[0]).days*96
                obs=int(states(part.iloc[start:start+96])[0])
                cap=f.capacity_mw.to_numpy()
                assert all(p.shape==(96,) and np.isfinite(p).all() and (p>=0).all() and (p<=cap).all()
                           for p in pred.values())
                losses={k:100*np.mean(abs(p-y)/cap) for k,p in pred.items()}
                prev=meta["previous"]
                days.append(dict(fold=fold,site=site,case_id=cid,date=date,cutoff=cut,
                                 observed=obs,jump=int(abs(obs-prev)==2),
                                 switch=int(obs!=prev),**meta,**losses))
                points.append(pd.DataFrame(dict(fold=fold,site=site,case_id=cid,time=f.time.to_numpy(),
                                               capacity_mw=cap,truth_mw=y,**pred)))
                if cid in ["C0902","C0407","C0609","B0910"]:
                    feat["case_id"]=cid
                    feat["time"]=f.time.to_numpy()
                    feat.to_csv(OUT/(cid+"_curve.csv"),index=False)
        print("Scored",fold,len(dates)*3,"site-days")
    pd.DataFrame(fit_log).to_csv(OUT/"fitted.csv",index=False)
    return pd.DataFrame(days),pd.concat(points,ignore_index=True)


def groups(r):
    return dict(rolling=np.ones(len(r),bool),jump=r.jump.eq(1),up=r.observed.sub(r.previous).eq(2),
                down=r.previous.sub(r.observed).eq(2),other=r.switch.gt(r.jump),stay=r.switch.eq(0),
                jump_excl_C0902=r.jump.eq(1)&r.case_id.ne("C0902"),
                rolling_excl_C0902=r.case_id.ne("C0902"),
                conflict=r.extreme_conflict.eq(1),activated=r.alpha3.sub(r.alpha4).gt(1.e-8),
                outside_development_jump=r.fold.eq("1001")&r.jump.eq(1))


def intervals(r):
    pairs=[("V4",name) for name in ["V3","NoWeek","OneDay","ThreeDays","NoTurns","NoClass",
                                      "NoRestore","RawK","NoProtection","NoLogit"]]
    delta=np.column_stack([(r[a]-r[b]).to_numpy() for a,b in pairs])
    dates=pd.factorize(r.date,sort=True)[0]
    rows=[]
    for block in [7,14]:
        rng=np.random.default_rng(20261220)
        freq=np.zeros((5000,r.date.nunique()))
        for fold in FOLDS:
            ids=np.unique(dates[r.fold==fold])
            n=len(ids)
            start=rng.integers(0,n,(len(freq),(n+block-1)//block))
            sample=(start[:,:,None]+np.arange(block)).reshape(len(freq),-1)[:,:n]%n
            np.add.at(freq,(np.arange(len(freq))[:,None],ids[sample]),1.)
        for label,sel in groups(r).items():
            if not sum(sel):
                continue
            weights=freq[:,dates[sel]]
            count=weights.sum(1)
            valid=count>0
            x=weights[valid]@delta[sel]/count[valid,None]
            lo,hi=np.quantile(x,[.025,.975],axis=0)
            for j,(a,b) in enumerate(pairs):
                rows.append(dict(left=a,right=b,group=label,n=sum(sel),block=block,
                                 usable=valid.sum(),delta=delta[sel,j].mean(),lo=lo[j],hi=hi[j]))
    pd.DataFrame(rows).to_csv(OUT/"intervals.csv",index=False)


def summarize(d):
    r=d[d.fold.isin(FOLDS)].copy()
    assert len(r)==729 and r.jump.sum()==30 and r.switch.sum()==226
    q={k:r[m] for k,m in groups(r).items()}
    q["dev"]=r[r.fold!="1001"]
    for fold in d.fold.unique():
        q[fold]=d[d.fold==fold]
        q[fold+"_jump"]=q[fold][q[fold].jump==1]
    rows=[]
    for label,g in q.items():
        for key in METHODS:
            delta=g[key]-g.V3
            rows.append(dict(group=label,n=len(g),method=key,nmae=g[key].mean(),
                             delta_pp=delta.mean(),median=g[key].median(),maximum=g[key].max(),
                             win=(delta<-1.e-6).sum(),loss=(delta>1.e-6).sum()))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/"summary.csv",index=False)
    print(tab.pivot(index="method",columns="group",values="nmae").loc[METHODS,
          ["rolling","jump","jump_excl_C0902","up","down","other","stay","1001","public","winter"]].round(4).to_string())
    for field in ["site","fold"]:
        part=r.groupby([field,"jump"])
        a=part[METHODS].mean()
        a.insert(0,"n",part.size())
        a.to_csv(OUT/("by_"+field+".csv"))
    jump=r[r.jump==1].copy()
    delta=jump.V4-jump.V3
    jump["delta_pp"]=delta
    jump["leave_out"]=(delta.sum()-delta)/(len(delta)-1)
    jump.to_csv(OUT/"jumps.csv",index=False)
    r[r.extreme_conflict==1].to_csv(OUT/"conflicts.csv",index=False)
    # Duration of yesterday's state is censored at the seven-day history limit.
    conflicts=r[r.extreme_conflict==1].copy()
    duration=conflicts.previous_pattern.map(lambda seq: len(seq)-len(seq.rstrip(seq[-1])))
    bucket=pd.cut(duration,[0,1,3,6,7],labels=["1d","2-3d","4-6d","7d+"])
    counts=conflicts.groupby(bucket.rename("run"),observed=True).agg(
        n=("date","size"),jump=("jump","sum"),stay=("switch",lambda x: (x==0).sum()),
        V3=("V3","mean"),V4=("V4","mean"),NoWeek=("NoWeek","mean"),OneDay=("OneDay","mean"))
    counts["variable"]=counts.n-counts.jump-counts.stay
    counts.to_csv(OUT/"conflict_duration.csv")
    rows=[]
    for name in ["V3","V4","NoWeek","OneDay","ThreeDays","NoProtection"]:
        alert=r[name+"_jump"]>=.5
        true=r.jump.eq(1)
        rows.append(dict(model=name,acc=(r[name+"_class"]==r.observed).mean(),
                         hit=(alert&true).sum(),miss=(~alert&true).sum(),false_alarm=(alert&~true).sum(),
                         brier=np.mean((r[name+"_jump"]-r.jump)**2)))
    pd.DataFrame(rows).to_csv(OUT/"alerts.csv",index=False)
    diag=[]
    for name,sub in [("dev",r[r.fold!="1001"]),("all",r)]:
        for j in range(3):
            s=sub[sub.observed==j]
            for band,b in [("full",s),("mid",s[(s.k>.45)&(s.k<.80)])]:
                n=b.n_incr.sum()
                cov=b.sab.sum()-b.sa.sum()*b.sb.sum()/n
                aa=b.saa.sum()-b.sa.sum()**2/n
                bb=b.sbb.sum()-b.sb.sum()**2/n
                diag.append(dict(period=name,state=j,band=band,days=len(b),pairs=n,
                                 increment_corr=cov/np.sqrt(aa*bb),avg_sigma=b.sigma.mean(),
                                 std_sigma=b.sigma.std(),thermal_rmse=b.joint_rmse.mean()))
    pd.DataFrame(diag).to_csv(OUT/"curve_diagnostics.csv",index=False)
    intervals(r)


def spacing(data):
    cut=pd.Timestamp("2025-08-19")
    train=data[data.time<cut]
    m=v.fit(train)
    items=[]
    for site,part in data.groupby("site"):
        for offset in range(8):
            dates=pd.date_range(cut+pd.Timedelta(days=7+offset),periods=12,freq="8D")
            for cid,h,f,y in cases(part,dates,False):
                assert h.time.min()>=cut and f.time.max()<pd.Timestamp("2025-11-30")
                pred=v.predict(m,h,f)
                old_pred=old.predict(m["base"],h,f)
                loss=lambda p:100.*np.mean(abs(p-y)/f.capacity_mw.to_numpy())
                items.append(dict(site=site,offset=offset,case_id=cid,V3=loss(old_pred),V4=loss(pred)))
    s=pd.DataFrame(items)
    assert s.groupby(["site","offset"]).size().eq(12).all()
    s.to_csv(OUT/"offset_days.csv",index=False)
    s.groupby("offset")[["V3","V4"]].mean().to_csv(OUT/"offsets.csv")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    data=load_data(args.data)
    d,p=replay(data)
    d.to_csv(OUT/"days.csv",index=False)
    p.to_csv(OUT/"points.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summarize(d)
    spacing(data)
