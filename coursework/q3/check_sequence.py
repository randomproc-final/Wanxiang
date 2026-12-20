"""Verify the default model with an unmodified student driver in isolation."""

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
student = Path(sys.argv[1]).resolve()
with TemporaryDirectory() as tmp:
    for name in ["run.py", "train.csv"]:
        shutil.copyfile(student / name, Path(tmp) / name)
    shutil.copyfile(root / "sequence_model.py", Path(tmp) / "solution.py")
    subprocess.run([sys.executable, "run.py"], cwd=tmp, check=True)

    # Replay the blind-test interface on public histories, in reverse order.
    data = pd.read_csv(student / "train.csv", parse_dates=["time"])
    cutoff = pd.Timestamp("2025-11-30")
    data[data.time < cutoff].to_csv(Path(tmp) / "train.csv", index=False)
    cases = []
    for site, d in data[data.time >= cutoff].groupby("site"):
        for i in range(4):
            cases.append(
                d.iloc[i * 768 : (i + 1) * 768].assign(case_id=f"{site}{i + 1:02d}")
            )
    cases = cases[::-1] + [cases[0].assign(case_id="Z99")]
    pd.concat([c.iloc[:672] for c in cases]).to_csv(
        Path(tmp) / "history.csv", index=False
    )
    pd.concat([c.iloc[672:] for c in cases])[
        ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp", "case_id"]
    ].to_csv(Path(tmp) / "forecast.csv", index=False)
    subprocess.run([sys.executable, "run.py", ".", "pred.csv"], cwd=tmp, check=True)
    actual = pd.read_csv(Path(tmp) / "pred.csv")
    np.testing.assert_array_equal(
        actual.query("case_id=='A01'").prediction_mw,
        actual.query("case_id=='Z99'").prediction_mw,
    )
    from sequence_model import DEFAULT

    expected = pd.read_csv(root / f"results/sequence/{DEFAULT}.csv")
    keys = ["case_id", "time"]
    pd.testing.assert_frame_equal(
        actual.query("case_id!='Z99'").sort_values(keys).reset_index(drop=True),
        expected[keys + ["prediction_mw"]].sort_values(keys).reset_index(drop=True),
        rtol=1e-6,
        atol=1e-6,
    )
    print(DEFAULT, "12 public cases matched, duplicate case unchanged")
