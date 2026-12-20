"""Day-ahead PV. All fitted information comes from train, all updates are case-local."""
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


# One daily harmonic and a constant. Temperature fluctuations are measured
# after projection, so the deterministic warming/cooling cycle is removed.
_PHASE = np.arange(SLOTS) * (2*np.pi/SLOTS)
_H = np.column_stack([np.ones(SLOTS), np.cos(_PHASE), np.sin(_PHASE)])
_PROJECTION = _H @ np.linalg.pinv(_H)
FEATURES = ("level", "curvature", "roughness", "temperature", "temp_diff", "ghi_diff")


def _observables(g, t):
    base, _, k, e, q = _summary(g, t)
    w = np.diff(t - t @ _PROJECTION, axis=1).std(axis=1)
    h = np.linalg.norm(np.diff(q, axis=1), axis=1) / np.linalg.norm(e, axis=1).clip(1.)
    x = np.column_stack([10*k, 20*(k-.6)**2, base[:, 1], base[:, 3], 30*w, 100*h])
    detail = q * (.10 / (.02 + w[:, None]))
    return x, k, e, q, detail


def _fit(train, columns):
    beta, counts, priors, banks = {}, {}, {}, []
    for site, part in train.groupby("site"):
        d = part.sort_values("time")
        if (len(d) < 8*SLOTS or len(d) % SLOTS or d.time.iloc[0].hour != 0
                or d.time.iloc[0].minute != 0 or not d.time.diff().dropna().dt.total_seconds().eq(900).all()):
            raise ValueError("Expected complete 15-minute days at each site")
        g, t = _array(d, "nwp_ghi"), _array(d, "nwp_temp")
        r, u = _array(d, "lmd_ghi"), _array(d, "lmd_temp")
        power = (d.power_mw / d.capacity_mw).to_numpy()
        beta[site] = np.linalg.lstsq(_conversion(r, u).reshape(-1, 3), power, rcond=None)[0]
        x, _, _, _, detail = _observables(g, t)
        _, z, y, e, v = _summary(r, u)
        counts[site] = np.bincount(3*z[:-1]+z[1:], minlength=9).reshape(3, 3)
        priors[site] = (np.bincount(z, minlength=3)+1.)/(len(z)+3.)
        banks.append((x[:, columns], z, y, e, v, detail))
    pooled = sum(counts.values()) + 1.
    pooled /= pooled.sum(axis=1, keepdims=True)
    transitions = {s: (n + 20*pooled)/(n.sum(axis=1, keepdims=True)+20)
                   for s, n in counts.items()}
    x, labels, y, e, v, detail = [np.concatenate(a) for a in zip(*banks)]
    experts = []
    for j in range(3):
        m = labels == j
        if not m.any():
            continue
        center, intercept = x[m].mean(0), y[m].mean()
        dx = x[m] - center
        cov = dx.T @ dx / len(dx) + .05*np.eye(dx.shape[1])
        precision = np.linalg.inv(cov)
        slope = precision @ (dx.T @ (y[m]-intercept) / len(dx))
        gain = (detail[m]*v[m]).sum() / max(np.square(detail[m]).sum(), 1.e-12)
        # Effective within-state dispersion relative to the daily envelope.
        v_total = v[m] + (y[m, None]-intercept)*e[m]
        spread = np.sqrt(np.square(v_total).sum()/max(np.square(e[m]).sum(), 1.))
        experts.append((j, center, precision, np.linalg.slogdet(cov)[1],
                        intercept, slope, gain, spread))
    return dict(beta=beta, transitions=transitions, priors=priors,
                experts=experts, columns=columns)


# One distance unit in (relative daily irradiance, temperature differences,
# normalized irradiance differences), before V2 feature multipliers.
BANDWIDTH = np.array([.04, .008, .0032])


def _signature(g, t):
    x = _observables(g, t)[0]
    return x[:, [0, 4, 5]] / np.array([10., 30., 100.])


def fit(train):
    model = _fit(train, list(range(len(FEATURES))))
    bank, labels = [], []
    for _, part in train.groupby("site"):
        d = part.sort_values("time")
        bank.append(_signature(_array(d, "nwp_ghi"), _array(d, "nwp_temp")))
        labels.append(_summary(_array(d, "lmd_ghi"), _array(d, "lmd_temp"))[1])
    classes = np.eye(3)[np.concatenate(labels)]
    model.update(bank=np.concatenate(bank), classes=classes, frequency=classes.mean(0))
    return model


def _case(model, history, forecast):
    if len(history) != 672 or len(forecast) != SLOTS:
        raise ValueError("Expected 7 historical days and one forecast day")
    s = forecast.site.iloc[0]
    if not history.site.eq(s).all() or not forecast.site.eq(s).all():
        raise ValueError("One site per case")
    last = history.iloc[-SLOTS:]
    prev = _summary(_array(last, "lmd_ghi"), _array(last, "lmd_temp"))[1][0]
    g, t = _array(forecast, "nwp_ghi"), _array(forecast, "nwp_temp")
    x, k, e, q, detail = _observables(g, t)
    ll = np.full(3, -np.inf)
    level, gain, scale = np.zeros((3, 3))
    for j, center, precision, logdet, intercept, slope, b, spread in model["experts"]:
        dx = x[0, model["columns"]] - center
        ll[j] = -.5*(logdet + dx @ precision @ dx)
        level[j] = intercept + dx @ slope
        gain[j], scale[j] = b, spread
    return dict(prior=model["transitions"][s][prev], static=model["priors"][s], prev=prev, ll=ll,
                level=level, gain=gain, scale=scale, e=e, q=q, k=k[0],
                detail=detail, g=g, t=t, cap=forecast.capacity_mw.to_numpy(float),
                beta=model["beta"][s])


def _posterior(case, prior=None, tau=.8):
    if prior is None:
        prior = case["prior"]
    logits = np.log(prior) + tau * case["ll"]
    p = np.exp(logits - logits.max())
    return p / p.sum()


def _convert(case, raw):
    corrected = np.where(case["g"] > 0, np.maximum(raw, 0.), 0.)
    ratio = _conversion(corrected, case["t"]) @ case["beta"]
    return ratio.ravel().clip(0., 1.) * case["cap"]


def _forecast(case, prob, *, mean=False, fixed=False):
    detail = .6*case["q"] if fixed else case["gain"][:, None]*case["detail"]
    loc = case["level"][:, None]*case["e"] + detail
    if mean:
        return _convert(case, prob @ loc)
    # Approximate the marginal irradiance distribution at each time by a
    # logistic mixture. Every median lies between the component locations.
    scale = np.maximum(case["scale"][:, None]*case["e"], 1.) / 1.7
    lo, hi = loc.min(0), loc.max(0)
    for _ in range(20):
        mid = (lo+hi)*.5
        cdf = 1./(1. + np.exp(np.clip((loc-mid)/scale, -60., 60.)))
        below = (prob @ cdf) < .5
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return _convert(case, (lo+hi)*.5)


def _evidence(model, case, bandwidth=1.):
    """Compare the forecast-only winner to locally observed weather regimes."""
    site_prior = case["static"]
    forecast = _posterior(case, site_prior)
    top, prev = int(forecast.argmax()), int(case["prev"])
    conflict = float(1.-forecast[prev]) if top != prev else 0.
    x = _signature(case["g"], case["t"])[0]
    diff = (model["bank"] - x) / (BANDWIDTH*bandwidth)
    distance = np.square(diff).sum(axis=1)
    nearest = float(np.sqrt(distance.min()))
    weights = np.exp(-.5*(distance-distance.min()))
    weights /= weights.sum()
    effective = 1./(weights @ weights)
    local = weights @ model["classes"]
    # Divide out the pooled class frequencies to avoid counting them twice.
    # A pseudo-observation from the pooled frequency stabilizes small samples.
    ratio = np.divide(local, model["frequency"], out=np.ones(3),
                      where=model["frequency"]>0.)
    likelihood = (effective*ratio+1.) / (effective+1.)
    support = case["prior"] * likelihood
    support /= support.sum()
    reliability = max(0., 2.*float(support[top])-1.) if nearest <= 3. else 0.
    return dict(top=top, conflict=conflict, reliability=reliability,
                effective=effective, nearest=nearest, support=support, local=local,
                likelihood=likelihood, forecast=forecast, alpha=1.-conflict*reliability)


def _adaptive(case, alpha):
    # Keep the site climatology. Only discount yesterday's log likelihood ratio.
    if alpha == 1.:
        return _posterior(case)
    static = case["static"]
    prior = static * (case["prior"]/static)**alpha
    return _posterior(case, prior)


def predict(models, history, forecast):
    case = _case(models, history, forecast)
    evidence = _evidence(models, case)
    return _forecast(case, _adaptive(case, evidence["alpha"]))

