"""Paired circular block bootstrap, resampling dates jointly for all sites."""

from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).parent / "results" / "sequence"
d = pd.read_csv(out / "rolling_days.csv")
days = d.groupby(d.case_id.str[1:])[["S0", "S1", "S2", "Ridge"]].mean()
n = len(days)
rng = np.random.default_rng(42)
rows = []
for length in (7, 14, 28):
    starts = rng.integers(n, size=(5000, (n + length - 1) // length, 1))
    ix = ((starts + np.arange(length)) % n).reshape(5000, -1)[:, :n]
    for ref in ("S0", "S2", "Ridge"):
        diff = (days.S1 - days[ref]).to_numpy()
        lo, hi = np.quantile(diff[ix].mean(1), [0.025, 0.975])
        rows.append([length, ref, diff.mean(), lo, hi, (diff < 0).sum(), n])
stats = pd.DataFrame(
    rows, columns=["block_days", "reference", "S1_delta_pp", "low", "high", "wins", "n"]
)
stats.to_csv(out / "paired.csv", index=False, lineterminator="\n")
print(stats.round(5).to_string(index=False))
