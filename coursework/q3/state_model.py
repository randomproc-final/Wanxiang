"""Site Markov prior, pooled forecast likelihood, analog-day irradiance correction.

All prediction-time summaries use only the supplied forecast and history.
The three labels describe irradiance curves, not the generator's hidden states.
"""
import numpy as np

SLOTS = 96


def _summary(ghi, temperature):
    """One row per day. Scale and shape extend the team's daylight proxy."""
    sun = ghi > 0
    length = sun.sum(1).clip(1)
    phase = (np.arange(SLOTS) - sun.argmax(1)[:, None] + .5) / length[:, None]
    envelope = (800 + 20 * (length - 48)).clip(100)[:, None]
    envelope = envelope * np.sin(np.pi * phase.clip(0, 1))**1.23 * sun
    k = ghi.sum(1) / envelope.sum(1).clip(1)
    deviation = ghi - k[:, None] * envelope
    u = deviation / (envelope + 50)
    roughness = 100 * np.abs(np.diff(u, axis=1)).sum(1) / length
    spread = 100 * np.sqrt(np.square(u).sum(1) / length)
    temp_delta = temperature.mean(1) - (13 + 1.6 * (length - 48))
    desc = np.column_stack([k / .10, roughness / .60, spread / 5, temp_delta / 5])
    label = np.where(roughness >= 5.5, 1, np.where(k > .68, 2, 0))
    return desc, label, k, envelope, deviation


def _array(d, name):
    return d[name].to_numpy(dtype=float).reshape(-1, SLOTS)


def _conversion(ghi, temp):
    g = ghi / 1000
    return np.stack((g, g * (temp - 25), g * g), axis=-1)


def fit(train):
    """Fit only on training days. Do not connect transitions across stations."""
    beta, counts, freqs = {}, {}, {}
    rows, labels, targets, residuals = [], [], [], []
    for site, part in train.groupby("site"):
        d = part.sort_values("time")
        if (len(d) < 8 * SLOTS or len(d) % SLOTS or d.time.iloc[0].hour != 0
                or d.time.iloc[0].minute != 0 or not d.time.diff().dropna().dt.total_seconds().eq(900).all()):
            raise ValueError("Expected consecutive 15-minute training days per site")
        g, t = _array(d, "nwp_ghi"), _array(d, "nwp_temp")
        r, u = _array(d, "lmd_ghi"), _array(d, "lmd_temp")
        p = (d.power_mw / d.capacity_mw).to_numpy()
        beta[site] = np.linalg.lstsq(_conversion(r, u).reshape(-1, 3), p, rcond=None)[0]
        x, _, _, _, q = _summary(g, t)
        _, z, k, _, v = _summary(r, u)
        counts[site] = np.bincount(3 * z[:-1] + z[1:], minlength=9).reshape(3, 3)
        freqs[site] = np.bincount(z, minlength=3)
        rows.append(x)
        labels.append(z)
        targets.append(k)
        residuals.append(np.stack([(q*v).sum(1), (q*q).sum(1)], axis=1))

    pool = sum(counts.values()) + 1.
    pool /= pool.sum(1, keepdims=True)
    transitions = {}
    for site, c in counts.items():
        posterior = c + 20 * pool
        transitions[site] = posterior / posterior.sum(1, keepdims=True)
    x, z, y, residual = map(np.concatenate, [rows, labels, targets, residuals])
    experts = []
    for i in range(3):
        sel = z == i
        if not sel.any():
            continue
        bank = x[sel]
        center = bank.mean(0)
        a = bank - center
        cov = a.T @ a / len(bank) + .05 * np.eye(4)
        gain = residual[sel].sum(0)
        experts.append((i, center, np.linalg.inv(cov), np.linalg.slogdet(cov)[1],
                        bank, y[sel], np.clip(gain[0]/max(gain[1], 1e-9), 0., 1.)))
    priors = {s: (v + 1.)/(v.sum()+3) for s, v in freqs.items()}
    return dict(beta=beta, transitions=transitions, priors=priors, experts=experts)


def _softmax(logits):
    a = np.exp(logits - logits.max())
    return a / a.sum()


def _weighted_median(v, w):
    order = v.argsort()
    return v[order[np.searchsorted(np.cumsum(w[order]), .5 * w.sum())]]


def predict_variants(models, history, forecast):
    """Compute paired counterfactuals from identical inputs, with no refits."""
    if len(history) != 672 or len(forecast) != 96:
        raise ValueError("Expected 672 history rows and 96 forecast rows")
    s = forecast.site.iloc[0]
    if not (history.site.eq(s).all() and forecast.site.eq(s).all()):
        raise ValueError("One site per case")
    g, t = _array(forecast, "nwp_ghi"), _array(forecast, "nwp_temp")
    r, u = _array(history, "lmd_ghi"), _array(history, "lmd_temp")
    x, _, k, e, q = _summary(g, t)
    _, z, observed_k, _, _ = _summary(r, u)
    cap = forecast.capacity_mw.to_numpy(dtype=float)

    def convert(raw):
        corrected = np.where(g > 0, np.maximum(raw, 0), 0)
        pv = _conversion(corrected, t) @ models["beta"][s]
        return pv.ravel().clip(0, 1) * cap

    idx, likelihood, weights, targets, gain = [], [], [], [], []
    for i, center, precision, logdet, bank, target, slope in models["experts"]:
        dx = x[0] - center
        idx.append(i)
        likelihood.append(-.5 * (logdet + dx @ precision @ dx))
        weights.append(_softmax(-.25 * np.square(bank-x).sum(axis=1)))
        targets.append(target)
        gain.append(slope)
    y = np.concatenate(targets)
    def estimate(prior):
        probability = _softmax(np.array(likelihood) + np.log(prior[idx]))
        w = np.concatenate([p * u for p, u in zip(probability, weights)])
        mean, median = w @ y, _weighted_median(y, w)
        return .5 * (mean + median), probability @ gain, probability

    transition = models["transitions"][s]
    h, a, prob = estimate(transition[z[-1]])
    static, _, _ = estimate(models["priors"][s])
    week, _, _ = estimate(transition[z].mean(0))
    # This baseline transfers yesterday's signed daily GHI level error.
    last = _summary(_array(history, "nwp_ghi")[-1:], _array(history, "nwp_temp")[-1:])[2]
    results = {
        "Physical": convert(g),
        "Bias1": convert(g + (observed_k[-1] - last[0]) * e),
        "NoHistory": convert(static * e + .6 * q),
        "Week": convert(week * e + .6 * q),
        "NoDetail": convert(h * e),
        "Markov": convert(h * e + .6 * q),
        "Adaptive": convert(h * e + a * q),
    }
    p = np.zeros(3)
    p[idx] = prob
    meta = dict(previous=int(z[-1]), forecast_k=float(k[0]), previous_k=float(observed_k[-1]),
                shift=abs(float(k[0] - observed_k[-1])), estimated_k=h,
                p_low=p[0], p_variable=p[1], p_high=p[2], gain=a)
    return results, meta


def predict(models, history, forecast):
    return predict_variants(models, history, forecast)[0]["Markov"]
