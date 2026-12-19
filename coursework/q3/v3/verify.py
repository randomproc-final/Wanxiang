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
        np.testing.assert_allclose(section.V3,pred[cid],rtol=0,atol=1e-10)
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
        result=driver()
        check("1.5792%" in result and "2.4727%" in result,"public output differs")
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
    for cid,h,f,_ in samples:
        changed=h.copy()
        changed.loc[changed.index[:-96],["lmd_ghi","nwp_ghi","lmd_temp","power_mw"]]=0.
        np.testing.assert_array_equal(pred[cid], predict_and_check(m,changed,f))
        np.testing.assert_array_equal(pred[cid], predict_and_check(m,h,f.assign(extra=99.)))
    print("PASS unchanged by earlier six days or irrelevant columns")
    # Reproduce every baseline and variant score directly from the exported MW values.
    from .study import METHODS
    source=(ROOT/"solution.py").read_text(encoding="utf-8-sig").replace("\r\n","\n").rstrip("\n")
    expected=json.loads((ROOT/"selection.json").read_text(encoding="utf-8-sig"))
    # The original PowerShell write ends with one LF plus one CRLF.
    digest=hashlib.sha256((source+"\n\r\n").encode("utf8")).hexdigest().upper()
    check(expected["selection"]==digest,"candidate differs from selection")
    for cid,h,f,_ in samples:
        c=solution._case(m,h,f)
        np.testing.assert_allclose(solution._adaptive(c,0.),solution._posterior(c,c["static"]))
        np.testing.assert_allclose(solution._adaptive(c,1.),solution._posterior(c))
        chk=solution._evidence(m,c)
        check(0.<=chk["alpha"]<=1. and 1.-1.e-10<=chk["effective"]<=len(m["bank"])+1.e-10,"bad gate")
        if c["prev"]==chk["top"]:
            check(chk["alpha"]==1.,"unexpected history discount")
        shifted=dict(m,bank=m["bank"]+1.e4)
        check(solution._evidence(shifted,c)["alpha"]==1.,"far from bank must revert to V2")
    check(len(m["bank"])==len(data[data.time<cutoff])//96,"analog bank length")
    print("PASS selected source, zero/full prior, agreement, out-of-support fallback, bank size")
    daily=pd.read_csv(out/"days.csv",dtype={"fold":str},parse_dates=["date","cutoff"])
    points=pd.read_csv(out/"points.csv.gz",dtype={"fold":str},parse_dates=["time"])
    check((daily.date>=daily.cutoff).all() and daily.case_id.is_unique,"time or case mixing")
    check(len(points)==741*96 and len(daily)==741 and points.groupby("case_id").size().eq(96).all(),"sizes")
    check(not points.duplicated(["site","time"]).any(),"duplicate time rows")
    summary=pd.read_csv(out/"summary.csv")
    r=daily[daily.fold!="public"]
    check(len(r)==729 and r.switched.sum()==226 and r.jump.sum()==30,"subgroup counts")
    np.testing.assert_allclose(r.alpha,1.-r.conflict*r.reliability,atol=1.e-12)
    check(((r.alpha>=0)&(r.alpha<=1)).all(),"out of range")
    np.testing.assert_allclose(r.loc[r.alpha==1.,"V2"],r.loc[r.alpha==1.,"V3"],atol=1.e-12)
    for name in METHODS:
        item=100.*((points[name]-points.truth_mw).abs()/points.capacity_mw)
        vals=item.groupby(points.case_id).mean()
        np.testing.assert_allclose(vals.loc[daily.case_id],daily[name],atol=1.e-10,rtol=0.)
        sums=summary[summary.method==name].set_index("group")
        for group,sel in [("rolling",r),("jump",r[r.jump==1]),("switch",r[r.switched==1]),
                          ("stay",r[r.switched==0]),("public",daily[daily.fold=="public"])]:
            np.testing.assert_allclose(sums.loc[group,"nmae"],sel[name].mean(),atol=1.e-10)
    check(abs(r.V3.mean()-2.578621)<1.e-6,"rolling score differs")
    check(((daily.V3-daily.Static).abs()<=daily.sensitivity+1.e-10).all(),"distance bound")
    print("PASS all",len(METHODS),"methods, all 71136 points, subgroups, alpha and absolute-error bound")


if __name__=="__main__":
    main()



