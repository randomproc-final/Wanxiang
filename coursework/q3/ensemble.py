"""Two-model convex combinations on out-of-fold predictions (MW)."""
import numpy as np
import pandas as pd

GRID = np.linspace(0., 1., 21)
SHIFT_LIMIT = .25
# Each weight is the fraction on the second forecast.
PAIRS = {"TS": ("Pair", "S1"), "MT": ("Markov", "Pair"), "MS": ("Markov", "S1")}


def _min_weight(frame, left, right):
    if frame.empty:
        raise ValueError("No weight training rows")
    x = frame[left].to_numpy()
    delta = frame[right].to_numpy() - x
    err = x - frame.truth_mw.to_numpy()
    c = frame.capacity_mw.to_numpy()
    # All stations have equal counts in the full set. The common denominator
    # cancels separately in each shift stratum.
    loss = [np.mean(abs(err + w * delta) / c) for w in GRID]
    return float(GRID[np.argmin(loss)])


def calibrate(past, pair):
    left, right = PAIRS[pair]
    fixed = _min_weight(past, left, right)
    weights = dict(fixed=fixed)
    for name, sel in (("small", past["shift"] < SHIFT_LIMIT),
                      ("large", past["shift"] >= SHIFT_LIMIT)):
        weights[name] = _min_weight(past[sel], left, right) if sel.any() else fixed
    return weights


def mix(left, right, shift, weights, mode):
    if mode == "gate":
        w = np.where(shift < SHIFT_LIMIT, weights["small"], weights["large"])
    elif mode == "equal":
        w = .5
    elif mode == "fixed":
        w = weights["fixed"]
    else:
        raise ValueError(mode)
    return left + w * (right - left)


def combinations(table):
    """0401 calibrates only. Every later window uses exclusively earlier folds.
    The public check carries forward the locked weights from before 1 October.
    """
    logs = []
    for key, (a, b) in PAIRS.items():
        table[key+"_equal"] = mix(table[a], table[b], None, {}, "equal")
        for fold in ["0601", "0801", "1001", "public"]:
            rows = table.fold.eq(fold)
            if not rows.any():
                continue
            cutoff = min(table.loc[rows, "time"].min(), pd.Timestamp("2025-10-01"))
            past = table[table.time < cutoff]
            assert not past.fold.eq("public").any()
            weights = calibrate(past, key)
            logs.append(dict(pair=key, left=a, right=b, fold=fold,
                             last_training_day=past.time.max().date(), **weights))
            for mode in ["fixed", "gate"]:
                table.loc[rows, key+"_"+mode] = mix(
                    table.loc[rows, a], table.loc[rows, b],
                    table.loc[rows, "shift"], weights, mode)
    return pd.DataFrame(logs)

