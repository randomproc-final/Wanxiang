"""Check unmodified course run.py, sample isolation, peer alignment and artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import numpy as np
import pandas as pd

import solution
from evaluate import ROOT, OUT, load_data, cases, windows, attach, read_peer, KEYS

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
    selection=json.loads((ROOT/"results/fusion/selection.json").read_text(encoding="utf8"))
    for name,sha in selection["sha256_lf"].items():
        raw=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        check(hashlib.sha256(raw).hexdigest()==sha,f"selection snapshot changed: {name}")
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
    public=pd.read_csv(out/"Markov.csv",parse_dates=["time"])
    check(len(public)==1152,"bad public length")
    for cid,h,f,label in samples:
        section=public[public.case_id==cid].sort_values("time")
        np.testing.assert_allclose(section.prediction_mw,pred[cid],rtol=0,atol=1e-10)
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
        for name in ["solution.py","state_model.py"]:
            shutil.copyfile(ROOT/name,tmp/name)
        result=driver()
        check("1.6331%" in result and "2.4727%" in result,"public output differs")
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
    p=read_peer("Pair",False)
    raw=p[KEYS+["truth_mw"]]
    for bad in [p.iloc[1:],pd.concat([p,p.iloc[:1]]),p.assign(truth_mw=p.truth_mw+.1)]:
        try:
            attach(raw,bad,"Pair")
        except ValueError:
            pass
        else:
            raise AssertionError("corrupt peer rows accepted")
    weights=pd.read_csv(out/"weights.csv",dtype={"fold":str})
    for row in weights.itertuples():
        cutoff=pd.Timestamp("2025-10-01") if row.fold=="public" else pd.Timestamp("2025"+row.fold)
        check(pd.Timestamp(row.last_training_day)<cutoff,"future calibration data")
    print("PASS missing/duplicate keys, label mismatch rejection and calibration cutoffs")


if __name__=="__main__":
    main()

