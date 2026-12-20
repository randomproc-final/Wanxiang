"""Check unmodified course run.py, sample isolation, reliability gate and artifacts."""
import argparse
import hashlib
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import numpy as np
import pandas as pd

from . import solution
import json
from evaluate import load_data, cases, windows
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

DRIVER_SHA="707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d"
PACKAGE_SHA="4f0fef74ea99eab7fbdba33532d122147072fac20206ceed6adecebad0da5158"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def predict_and_check(m,h,f):
    pred=solution.predict(m,h.copy(),f.copy())
    check(pred.shape==(96,) and np.isfinite(pred).all(), "invalid array")
    check((pred>=0).all() and (pred<=f.capacity_mw.to_numpy()).all(), "invalid bounds")
    return pred


def main():
    p=argparse.ArgumentParser()
    p.add_argument("zip",type=Path)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    out=args.out
    print("Python",sys.version.split()[0],"numpy",np.__version__,"pandas",pd.__version__)
    check(hashlib.sha256(args.zip.read_bytes()).hexdigest()==PACKAGE_SHA,"unexpected student ZIP")
    data=load_data(args.zip)
    _,cutoff,dates=next(windows(data,True))
    samples=[c for _,d in data.groupby("site") for c in cases(d,dates,True)]
    m=solution.fit(data[data.time<cutoff])
    snapshot=pickle.dumps(m)
    pred={cid:predict_and_check(m,h,f) for cid,h,f,_ in samples}
    for cid,h,f,_ in reversed(samples):
        np.testing.assert_array_equal(pred[cid],predict_and_check(m,h,f))
    check(pickle.dumps(m)==snapshot,"fit object mutated")
    z=samples[0][2].assign(nwp_ghi=0.)
    np.testing.assert_array_equal(predict_and_check(m,samples[0][1],z),np.zeros(96))
    public=pd.read_csv(out/"points.csv.gz",dtype={"fold":str},parse_dates=["time"])
    public=public[public.fold=="public"]
    check(len(public)==1152,"bad public length")
    for cid,h,f,label in samples:
        section=public[public.case_id==cid].sort_values("time")
        np.testing.assert_allclose(section.V4,pred[cid],rtol=0,atol=1e-10)
        np.testing.assert_allclose(section.truth_mw,label,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(section.time.to_numpy(),f.time.to_numpy())
    print("PASS 12 cases, 1152 points, reverse order, repeatability, immutable model, zero GHI")
    # Test the actual CSV branch of the driver using fabricated case identifiers.
    # This is only an interface test: these labels were part of the full-year training set.
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        with ZipFile(args.zip) as src:
            for name in ("train.csv","run.py","solution.py"):
                (tmp/name).write_bytes(src.read(name))
        def driver(*argv):
            return subprocess.check_output([sys.executable,"-B","run.py",*argv],cwd=tmp,text=True)
        baseline=driver()
        check("1.8383%" in baseline and "2.4727%" in baseline,"original scores differ")
        print("Original driver and solution:\n"+baseline.strip())
        for name in ["solution.py"]:
            shutil.copyfile(ROOT/name,tmp/name)
        (tmp/"v3").mkdir()
        for name in ["solution.py","__init__.py"]:
            shutil.copyfile(ROOT.parent/"v3"/name,tmp/"v3"/name)
        result=driver()
        check("1.2521%" in result and "2.4727%" in result,"public output differs")
        print("Original driver and selected solution:\n"+result.strip())
        pd.concat([h.assign(case_id=cid) for cid,h,f,_ in samples[::-1]]).to_csv(tmp/"history.csv",index=False)
        pd.concat([f.assign(case_id=cid) for cid,h,f,_ in samples[::-1]]).to_csv(tmp/"forecast.csv",index=False)
        driver(".","predicted.csv")
        observed=pd.read_csv(tmp/"predicted.csv",parse_dates=["time"])
        refit=solution.fit(data)
        check(len(observed)==1152,"file size")
        for cid,h,f,_ in samples:
            a=observed[observed.case_id==cid]
            np.testing.assert_array_equal(a.time.to_numpy(),f.time.to_numpy())
            np.testing.assert_allclose(a.prediction_mw,predict_and_check(refit,h,f),atol=1e-10,rtol=0)
        check(hashlib.sha256((tmp/"run.py").read_bytes()).hexdigest()==DRIVER_SHA,"driver was modified")
    print("PASS file-mode interface, full training, input order, driver SHA256")
    from .study import METHODS,FOLDS
    selected=json.loads((ROOT/"selection.json").read_text(encoding="utf8"))
    for name,digest in selected["sha256_text"].items():
        raw=(ROOT.parent/name).read_text(encoding="utf-8-sig").strip().encode("utf8")
        check(hashlib.sha256(raw).hexdigest()==digest,"selection drift")
    print("PASS V3/V4 source digests")
    for cid,h,f,_ in samples:
        f0=f.assign(ignored_label=-9.,power_mw=1.e5,lmd_ghi=1.e5,lmd_temp=-500.)
        np.testing.assert_allclose(pred[cid],predict_and_check(m,h.assign(power_mw=0.),f0),atol=1.e-10)
        # Break the simulated temperature/irradiance relationship.
        bad=f.assign(nwp_temp=f.nwp_temp.to_numpy()+np.arange(96)%2)
        check("feat" not in solution._case(m,h,bad),"failed to detect broken curve")
        y3=solution.base.predict(m["base"],h,bad)
        np.testing.assert_array_equal(y3,predict_and_check(m,h,bad))
    print("PASS forbidden columns ignored, unsupported curve reverts to V3")
    d=pd.read_csv(out/"days.csv",parse_dates=["date","cutoff"],
                  dtype={"fold":str,"previous_pattern":str})
    p=pd.read_csv(out/"points.csv.gz",dtype={"fold":str},parse_dates=["time"])
    s=pd.read_csv(out/"summary.csv")
    check(len(d)==876 and d.case_id.is_unique and len(p)==876*96,"case alignment")
    check(not p.duplicated(["site","time"]).any(),"duplicate site/time")
    check(d.previous_pattern.str.len().eq(7).all(),"history length")
    check((d.date>=d.cutoff).all() and p.groupby("case_id").size().eq(96).all(),"window order")
    check(((d.alpha4>=0)&(d.alpha4<=d.alpha3+1.e-12)).all(),"invalid prior discount")
    np.testing.assert_allclose(d.alpha4,d.alpha3*(1-d.extreme_conflict*d.shock*(1-d.variable)),atol=1.e-12)
    r=d[d.fold.isin(FOLDS)]
    check(len(r)==729 and r.jump.sum()==30 and r.switch.sum()==226,"incorrect groups")
    check(r.site.value_counts().eq(243).all(),"site balance")
    check((np.abs(r.observed-r.previous).eq(2)==r.jump.eq(1)).all(),"jump definition")
    r0=r[r.extreme_conflict==0]
    np.testing.assert_allclose(r0.V4,r0.NoWeek,atol=1.e-10)
    for name in METHODS:
        a=100.*(p[name]-p.truth_mw).abs()/p.capacity_mw
        np.testing.assert_allclose(a.groupby(p.case_id).mean().loc[d.case_id],d[name],atol=1.e-9,rtol=0.)
        t=s[s.method==name].set_index("group")
        for group,subset in [("rolling",r),("public",d[d.fold=="public"]),("winter",d[d.fold=="winter"]),
                              ("jump",r[r.jump==1]),("jump_excl_C0902",r[(r.jump==1)&(r.case_id!="C0902")])]:
            np.testing.assert_allclose(subset[name].mean(),t.loc[group,"nmae"],atol=1.e-10,rtol=0.)
    expected=np.array([2.426121,1.784028,1.25209])
    np.testing.assert_allclose([r.V4.mean(),r[r.jump==1].V4.mean(),d[d.fold=="public"].V4.mean()],
                               expected,atol=1.e-5,rtol=0.)
    study3=ROOT.parent/"v3/results/days.csv"
    if study3.exists():
        prior=pd.read_csv(study3,dtype={"fold":str})
        comp=d[d.fold!="winter"].merge(prior,on=["case_id","site","fold"],validate="1:1")
        check(len(comp)==741,"V3 alignment")
        np.testing.assert_allclose(comp.V3_x,comp.V3_y,atol=1.e-8,rtol=0.)
        np.testing.assert_array_equal(comp.jump_x,comp.jump_y)
        print("PASS 741 original V3 daily scores and direct-jump labels")
    perturb=pd.read_csv(out/"stress_days.csv",dtype={"fold":str})
    np.testing.assert_allclose(perturb.set_index("case_id").loc[r.case_id,"original"],r.V4,atol=1.e-9)
    indexed=perturb.set_index("case_id").loc[r.case_id]
    check(np.isfinite(indexed.permuted).all(), "invalid order control")
    fixed=r[(r.extreme_conflict==0) | (r.turn==0)]
    np.testing.assert_allclose(indexed.loc[fixed.case_id,"permuted"],fixed.V4,atol=1.e-9)
    duration=pd.read_csv(out/"conflict_duration.csv")
    np.testing.assert_array_equal(duration[["n","jump","variable","stay"]].sum(),[57,28,17,12])
    np.testing.assert_allclose(duration.n@duration.V4/57,r[r.extreme_conflict==1].V4.mean(),atol=1.e-9)
    print("PASS conflict duration and permutation invariance for unchanged histories")
    print("PASS",len(METHODS),"methods,",len(p),"points, no-overlap, weekly exposure, direct transitions and stress checks")


if __name__=="__main__":
    main()
