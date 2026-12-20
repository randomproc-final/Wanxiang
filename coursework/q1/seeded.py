"""Invoke the upstream CLI in-process to seed sklearn's default RNG."""

import random
import runpy
import sys

import numpy as np

random.seed(42)
np.random.seed(42)
sys.path.insert(0, "examples")

if "AutoRandomForest" in sys.argv:
    from mlforecast import auto

    def forest_space(trial):
        return {
            "n_estimators": 64,
            "criterion": "squared_error",
            "random_state": 42,
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 100),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        }

    # Supply the optional config without changing upstream files.
    from functools import partial

    auto.AutoRandomForest = partial(auto.AutoRandomForest, config=forest_space)

runpy.run_path("examples/pvod_models_pipeline.py", run_name="__main__")
