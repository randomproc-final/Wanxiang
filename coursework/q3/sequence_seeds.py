"""Additional rolling runs only. Do not replace the default predictions."""

from pathlib import Path
import subprocess
import sys
import tempfile
import pandas as pd

root = Path(__file__).resolve().parent
tables = []
with tempfile.TemporaryDirectory() as tmp:
    for seed in [7, 2026]:
        subprocess.run(
            [
                sys.executable,
                str(root / "benchmark_sequence.py"),
                sys.argv[1],
                "--out",
                tmp,
                "--seed",
                str(seed),
            ],
            check=True,
        )
        tables.append(pd.read_csv(Path(tmp) / "rolling.csv").assign(seed=seed))
pd.concat(tables).to_csv(
    root / "results/sequence/extra_seeds.csv", index=False, lineterminator="\n"
)
