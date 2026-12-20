"""Split the shared table into independent CSVs for team comparisons."""
from argparse import ArgumentParser
from pathlib import Path
import pandas as pd

from .study import METHODS, OUT


def main():
    parser = ArgumentParser()
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    args.target.mkdir(exist_ok=True, parents=True)
    p = pd.read_csv(OUT/"points.csv.gz", dtype={"fold":str})
    for label, subset in [("rolling_",p[~p.fold.isin(["public","winter"])]),("winter_",p[p.fold=="winter"]),("",p[p.fold=="public"])]:
        for method in METHODS:
            cols = ["fold", "site", "case_id", "time", "truth_mw", method]
            result = subset[cols].rename(columns={method:"prediction_mw"})
            result.to_csv(args.target/(label+method+".csv"), index=False)


if __name__=="__main__":
    main()
