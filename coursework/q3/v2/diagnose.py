"""Scoring only. This module is never imported by the submitted solution."""
import numpy as np
import pandas as pd
from . import solution as v

KEY = ["site", "case_id", "fold"]
PAIRS = [("Pair", "S1"), ("Markov", "Pair"), ("V2", "Markov"),
         ("V2", "Pair"), ("V2", "S1"), ("V2", "Static")]


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def lag_table(data, out):
    result = []
    for site, group in data[data.time < "2025-11-30"].groupby("site"):
        ghi = v._array(group, "lmd_ghi")
        _, z, k, _, _ = v._summary(ghi, v._array(group, "lmd_temp"))
        f = v._summary(v._array(group, "nwp_ghi"), v._array(group, "nwp_temp"))[2]
        # Descriptive statistics only. Do not feed either current label into a forecast.
        within = k - np.array([k[z==j].mean() for j in range(3)])[z]
        share = np.bincount(z, minlength=3)/len(z)
        mat = np.bincount(3*z[:-1]+z[1:], minlength=9).reshape(3,3)
        mat = mat/mat.sum(1,keepdims=True)
        # Exact finite-sample covariance split after subtracting state means.
        level = k - within
        for i in range(1,8):
            def cov(x,y):
                return np.cov(x[:-i],y[i:],ddof=0)[0,1]
            total=cov(k,k)
            between=cov(level,level)
            remainder=cov(within,within)
            cross=cov(level,within)+cov(within,level)
            np.testing.assert_allclose(total,between+remainder+cross,atol=1.e-12)
            stats = {name:corr(x[i:],x[:-i]) for name,x in
                     [("energy",ghi.sum(1)),("intensity",k),("within_state",within),
                      ("forecast",f),("bias",k-f)]}
            result.append(dict(site=site,lag=i,n=len(z)-i,stay=np.mean(z[i:]==z[:-i]),
                               cov=total,level_cov=between,cross_cov=cross,residual_cov=remainder,
                               iid=share@share,markov=share@np.diag(np.linalg.matrix_power(mat,i)),**stats))
    pd.DataFrame(result).to_csv(out/"lag.csv", index=False)


def optimum(a, b):
    """Exact capacity-normalized L1 minimizer for the share on the right."""
    delta = b-a
    nz = delta!=0.
    if not nz.any():
        return 0.
    val, wt = -a[nz]/delta[nz], np.abs(delta[nz])
    order = np.argsort(val)
    idx = np.searchsorted(np.cumsum(wt[order]), .5*wt.sum())
    return float(np.clip(val[order[idx]], 0., 1.))


def errors(frame, col):
    return ((frame[col]-frame.truth_mw)/frame.capacity_mw).to_numpy()


def fusion(frame, out):
    rolling = frame[frame.fold!="public"]
    parts, weights = [], []
    for left,right in PAIRS:
        a,b = errors(rolling,left), errors(rolling,right)
        pos = rolling.truth_mw.to_numpy()>0
        both = pos & (a!=0) & (b!=0)
        x, y = a.reshape(-1,96), b.reshape(-1,96)
        sun = rolling.daylight.to_numpy().reshape(-1,96)
        # Remove a separate daily daylight mean from each error curve.
        x0 = x - (x*sun).sum(1,keepdims=True)/sun.sum(1,keepdims=True)
        y0 = y - (y*sun).sum(1,keepdims=True)/sun.sum(1,keepdims=True)
        gap = 50.*(np.abs(b).mean()-np.abs(a).mean())
        cancel = 100.*np.mean(np.where(a*b<0, np.minimum(abs(a),abs(b)), 0.))
        change = 100.*np.mean(abs((a+b)*.5)-abs(a))
        np.testing.assert_allclose(change, gap-cancel, atol=1.e-10)
        parts.append(dict(left=left,right=right,all_r=corr(a,b),positive_r=corr(a[pos],b[pos]),
                          n_pos=pos.sum(),n_both=both.sum(),same_sign=np.mean(a[both]*b[both]>0),
                          mean_r=corr(x.mean(1),y.mean(1)),centered_r=corr(x0[sun],y0[sun]),
                          gap_cost_pp=gap,cancel_pp=cancel,net_pp=change))
        for fold in ["0601","0801","1001","public"]:
            test = frame[frame.fold==fold]
            past = rolling[rolling.time<min(test.time.min(),pd.Timestamp("2025-10-01"))]
            a0,b0=errors(past,left),errors(past,right)
            a1,b1=errors(test,left),errors(test,right)
            assert past.time.max() < test.time.min()
            w = optimum(a0,b0)
            data = dict(left=left,right=right,fold=fold,n=len(test)//96,cut=past.time.max().date(),w=w)
            # Conditional experiment: learn weights only from earlier labeled days,
            # separate cases according to the current forecast's switch probability.
            gate = np.full(len(test),w)
            for level,name in enumerate(["stay","switch"]):
                m=(past.p_switch.to_numpy()>=.5)==level
                sub = optimum(a0[m],b0[m]) if m.any() else w
                data["w_"+name]=sub
                gate[(test.p_switch.to_numpy()>=.5)==level] = sub
            for label, weight in [("alone",0.),("equal",.5),("exact",w),("gate",gate)]:
                data[label]=100.*np.mean(abs(a1+weight*(b1-a1)))
            weights.append(data)
    pd.DataFrame(parts).to_csv(out/"correlation.csv",index=False)
    pd.DataFrame(weights).to_csv(out/"weights.csv",index=False)


def intervals(days, out):
    # All three sites and all 96 slots of a given day move together.
    # Circular moving blocks stay within the same fit window.
    rows=[]
    pairs=[("V2","Markov"),("V2","Static"),("V2","Mean"),("V2","FixedDetail"),
           ("V2","Order2"),("V2","NoTempDiff"),("V2","WeekVote"),("V2","Pair")]
    cols=list(dict.fromkeys(j for pair in pairs for j in pair))
    for length in [7,14]:
        rng=np.random.default_rng(20261219)
        draws=[]
        for _,g in days.groupby("fold"):
            x=g.groupby("date")[cols].mean().to_numpy()
            starts=rng.integers(0,len(x),size=(5000,(len(x)+length-1)//length))
            idx=(starts[:,:,None]+np.arange(length))%len(x)
            draws.append(x[idx.reshape(len(idx),-1)[:,:len(x)]].sum(1))
        means=pd.DataFrame(sum(draws)/days.date.nunique(),columns=cols)
        for a,b in pairs:
            lo,hi=np.quantile(means[a]-means[b],[.025,.975])
            rows.append(dict(left=a,right=b,block=length,delta=(days[a]-days[b]).mean(),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(out/"intervals.csv",index=False)


def analyze(data, points, days, out, names, state_names):
    lag_table(data,out)
    losses=points[names].sub(points.truth_mw,axis=0).abs().div(points.capacity_mw,axis=0)*100
    d=days.merge(pd.concat([points[KEY],losses],axis=1).groupby(KEY).mean().reset_index(),
                 on=KEY,validate="1:1")
    assert len(d)==741
    d.to_csv(out/"days.csv",index=False)
    r=d[d.fold!="public"].copy()
    summary=d.groupby("fold")[names].mean().T
    summary["dev"]=r[r.fold!="1001"][names].mean()
    summary["rolling"]=r[names].mean()
    summary.to_csv(out/"summary.csv")
    print(summary.round(4).to_string())
    r["risk"]=pd.cut(r.p_switch,[-.01,.1,.3,.5,.7,.9,1.])
    for field in ("site","switched","risk"):
        group=r.groupby(field,observed=True)
        tab=group[["switched","p_switch","Markov","Static","WeekVote","Order2","V2","Pair","S1"]].mean()
        tab.insert(0,"n",group.size())
        tab.index.name="group"
        tab.to_csv(out/f"by_{field}.csv")
    target=np.eye(3)[r.observed.to_numpy(int)]
    results=[]
    for name in state_names:
        prob=r[[name+"_p"+str(i) for i in range(3)]].to_numpy()
        np.testing.assert_allclose(prob.sum(1),1.)
        risk=1.-prob[np.arange(len(r)),r.previous.to_numpy(int)]
        results.append(dict(model=name,acc=np.mean(prob.argmax(1)==r.observed),
                    brier=np.sum((prob-target)**2,axis=1).mean(),
                    logloss=-np.mean(np.log((prob*target).sum(1).clip(1.e-15))),
                    switch_brier=np.mean((risk-r.switched)**2),vote_acc=np.mean((risk>=.5)==r.switched)))
    pd.DataFrame(results).to_csv(out/"scores.csv",index=False)
    switch=[]
    for name, pred in [("Always stay",np.zeros(len(r))),("Transition",r.prior_switch),
                       ("Absolute shift", (r["shift"]>=.25).astype(float)),("Posterior",r.p_switch)]:
        yes=np.asarray(pred)>=.5
        event=r.switched.to_numpy()==1
        switch.append(dict(method=name,predicted=yes.sum(),hit=(yes&event).sum(),
                           missed=(~yes&event).sum(),false_alarm=(yes&~event).sum(),
                           accuracy=(yes==event).mean(),brier=np.mean((pred-event)**2)))
    pd.DataFrame(switch).to_csv(out/"switch.csv",index=False)
    f=r[r.fold!="1001"].copy()
    f["band"]=pd.cut(f.forecast_k,[.15,.35,.45,.55,.65,.75,.85,1.25])
    f.groupby(["band","observed"],observed=True).temp_diff.agg(["size","mean","std"]).to_csv(out/"texture.csv")
    r.groupby(r.p_switch.ge(.5).rename("predicted_switch")).agg(
        n=("site","size"),actual=("switched","mean"),posterior=("p_switch","mean"),
        static=("Static","mean"),v2=("V2","mean")).to_csv(out/"predicted.csv")
    intervals(r,out)
    fusion(points.merge(d[KEY+["p_switch"]],on=KEY,validate="m:1",sort=False),out)

