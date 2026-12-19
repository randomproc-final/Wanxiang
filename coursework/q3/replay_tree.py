"""Run in isolation without overwriting the student solution or group entry."""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    with zipfile.ZipFile(sys.argv[1]) as package:
        for name in ("train.csv", "run.py", "solution.py"):
            (work / name).write_bytes(package.read(name))

    def run(*args, cwd=work):
        subprocess.run(
            [sys.executable, *args],
            cwd=cwd,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )

    run("run.py")
    for src in ["tree_model.py", "features.py"]:
        shutil.copy(src, work)
    shutil.copy("tree_solution.py", work / "solution.py")
    run("run.py")
    for args in ([], ["--public"]):
        run("benchmark.py", str(work / "train.csv"), *args, cwd=".")
    run("tree_stats.py", cwd=".")
    run("tree_figures.py", cwd=".")
