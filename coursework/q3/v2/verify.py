"""Check unmodified course run.py, sample isolation, peer alignment and artifacts."""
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
from .diagnose import optimum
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
        np.testing.assert_allclose(section.V2,pred[cid],rtol=0,atol=1e-10)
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
        check("1.5766%" in result and "2.4727%" in result,"public output differs")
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
    # Compare weighted-median optimum with a dense grid, including ties.
    rng=np.random.default_rng(5812)
    for n in [1,2,9,127,301]:
        for _ in range(20):
            a,b=rng.normal(size=(2,n))
            b[::5]=a[::5]
            w=optimum(a,b)
            vals=np.mean(abs(a+np.linspace(0.,1.,1001)[:,None]*(b-a)),axis=1)
            check(0<=w<=1 and np.mean(abs(a+w*(b-a)))<=vals.min()+1.e-12,"L1 optimum")
    weights=pd.read_csv(out/"weights.csv",dtype={"fold":str})
    for row in weights.itertuples():
        cutoff=pd.Timestamp("2025-10-01") if row.fold=="public" else pd.Timestamp("2025"+row.fold)
        check(pd.Timestamp(row.cut)<cutoff,"future calibration data")
    corr=pd.read_csv(out/"correlation.csv")
    np.testing.assert_allclose(corr.net_pp,corr.gap_cost_pp-corr.cancel_pp,atol=1.e-10,rtol=0.)
    tab=pd.read_csv(out/"summary.csv",index_col=0)
    check(abs(tab.loc["V2","rolling"]-2.5901)<.00005,"rolling score")
    days=pd.read_csv(out/"days.csv",dtype={"fold":str})
    roll=days[days.fold!="public"]
    check(len(roll)==729 and roll.groupby("site").size().eq(243).all(),"invalid counts")
    np.testing.assert_allclose(roll.V2.mean(),tab.loc["V2","rolling"])
    print("PASS L1 optimum vs grid, calibration cutoffs, decomposition identity, rolling counts and score")


if __name__=="__main__":
    main()

