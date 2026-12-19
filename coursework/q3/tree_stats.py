"""Paired circular moving-block bootstrap, preserving station co-movement."""

from pathlib import Path

import numpy as np
import pandas as pd

folder = Path("results/tree")
d = pd.read_csv(folder / "rolling_days.csv")
daily = d.groupby(d.case_id.str[1:]).mean(numeric_only=True)
rng = np.random.default_rng(42)
n = len(daily)
rows = []
for length in (7, 14, 28):
    start = rng.integers(n, size=(5000, (n + length - 1) // length, 1))
    ix = ((start + np.arange(length)) % n).reshape(5000, -1)[:, :n]
    for a, b in [
        ("T1", "T0"),
        ("T3", "T2"),
        ("T5", "T6"),
        ("Pair", "Ridge"),
        ("Pair", "T3"),
    ]:
        delta = (daily[a + "_err"] - daily[b + "_err"]).to_numpy()
        low, high = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975])
        rows.append([length, a, b, delta.mean(), low, high, (delta < 0).sum(), n])
table = pd.DataFrame(
    rows,
    columns=["days", "method", "reference", "delta_pp", "low", "high", "wins", "n"],
)
table.to_csv(folder / "paired.csv", index=False)
print(table.round(4).to_string(index=False))
