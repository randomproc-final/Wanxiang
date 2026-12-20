"""One row per quarter-hour. All daily summaries use forecasts only."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def design(history, future=None):
    # For training, day d only gets observations from d-7 through d-1.
    f = history.iloc[672:] if future is None else future

    def lag(x):
        a = x.to_numpy().reshape(-1, 96)
        return sliding_window_view(a, 7, axis=0)[: len(f) // 96]

    power = lag(history.power_mw / history.capacity_mw)
    bias = lag(history.lmd_ghi - history.nwp_ghi)
    g = f.nwp_ghi.to_numpy().reshape(-1, 96)
    t = f.nwp_temp.to_numpy().reshape(-1, 96)
    slot = np.arange(96)[None, :]
    site = f.site.map({"A": 0, "B": 1, "C": 2}).to_numpy().reshape(g.shape)
    base = [site, slot, g, t]
    hist = [power[:, :, -1], power.mean(2), power.std(2), bias[:, :, -1], bias.mean(2)]
    # Approximate the solar envelope by a sine arch over the forecast daylight span.
    lit = g > 0
    width = lit.sum(1, keepdims=True).clip(1)
    phase = (slot - lit.argmax(1)[:, None] + 0.5) / width
    envelope = np.sin(np.pi * phase.clip(0, 1)) * (800 + 20 * (width - 48))
    scale = envelope.sum(1, keepdims=True).clip(1)
    daily = g.sum(1, keepdims=True) / scale
    rough = np.abs(np.diff(g, n=2, axis=1)).sum(1, keepdims=True) / scale
    padded = np.pad(g, ((0, 0), (4, 4)))
    local = sliding_window_view(padded, 9, axis=1).mean(2)
    shape = [
        envelope,
        daily,
        rough,
        local,
        g / (envelope + 25),
        g - daily * envelope,
        np.ptp(t, axis=1, keepdims=True),
    ]
    recent = [
        bias[:, :, -1].mean(1, keepdims=True),
        bias.mean((1, 2))[:, None],
        power[:, :, -1].max(1, keepdims=True),
    ]
    # Yesterday's transmission and variability proxy an unobserved daily regime.
    obs = lag(history.lmd_ghi)
    total = obs.sum(1) / scale
    texture = np.abs(np.diff(obs, n=2, axis=1)).sum(1) / scale
    state = [
        total[:, -1:],
        total.mean(1, keepdims=True),
        texture[:, -1:],
        daily - total[:, -1:],
        bias[:, :, -1].sum(1, keepdims=True) / scale,
        daily * envelope,
        local / (envelope + 25),
    ]
    # Scale-free residual variant. Element 4 is the natural error scale.
    factor = (envelope + 40) / 1000
    scaled = [
        site,
        phase,
        g,
        t,
        factor,
        daily,
        rough,
        local / (envelope + 25),
        g / (envelope + 25),
        (g - local) / (envelope + 25),
        *state[:5],
        power[:, :, -1] / factor,
        power.mean(2) / factor,
        bias.mean(2) / factor,
    ]

    def matrix(cols):
        return np.column_stack([np.broadcast_to(c, g.shape).ravel() for c in cols])

    return {
        key: matrix(cols)
        for key, cols in {
            "T0": base,
            "T1": base + hist,
            "T2": base + shape,
            "T3": base + shape + hist + recent,
            "T4": base + shape + state,
            "T5": scaled,
            "T6": scaled[:10],
        }.items()
    }
