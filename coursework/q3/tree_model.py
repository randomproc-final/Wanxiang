"""CPU-only tree candidate for the group interface."""

import numpy as np
from features import design
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

SELECTED = "Pair"


def fit(train, variant=SELECTED):
    if variant == "Pair":
        return tuple(fit(train, k) for k in ("T3", "T5"))
    parts, targets = [], []
    for _, d in train.sort_values("time").groupby("site"):
        parts.append(design(d)[variant])
        targets.append((d.power_mw / d.capacity_mw).to_numpy()[672:])
    x, y = np.vstack(parts), np.concatenate(targets)
    day = x[:, 2] > 0
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=100,
        max_leaf_nodes=12,
        min_samples_leaf=100,
        learning_rate=0.07,
        l2_regularization=1,
        early_stopping=False,
        random_state=42,
    )
    with threadpool_limits(limits=1):
        w = x[day, 4] if variant in ("T5", "T6") else np.ones(day.sum())
        model.fit(x[day], (y[day] - 0.82 * x[day, 2] / 1000) / w, sample_weight=w)
    return variant, model


def estimate(models, x, capacity):
    with threadpool_limits(limits=1):
        r = models[1].predict(x)
    if models[0] in ("T5", "T6"):
        r *= x[:, 4]
    return np.where(x[:, 2] > 0, (r + 0.82 * x[:, 2] / 1000).clip(0, 1), 0) * capacity


def predict(models, history, forecast):
    assert len(history) == 672 and len(forecast) == 96
    features = design(history, forecast)
    components = (models,) if isinstance(models[0], str) else models
    return np.mean(
        [
            estimate(m, features[m[0]], forecast.capacity_mw.to_numpy())
            for m in components
        ],
        axis=0,
    )
