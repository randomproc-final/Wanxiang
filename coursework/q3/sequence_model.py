"""Next-day PV models. Only fit reads training targets; predict is stateless."""

import numpy as np
import torch
from torch import nn

SEED = 42
EPOCHS = 30
BATCH = 64
LR = 0.003
DEFAULT = "S1"


def daily(frame):
    # Fixed physical scales; no statistics shared between cases.
    p = (frame.power_mw / frame.capacity_mw).to_numpy().reshape(-1, 96)
    g = frame.lmd_ghi.to_numpy().reshape(-1, 96) / 1000
    t = frame.lmd_temp.to_numpy().reshape(-1, 96) / 30
    dg = g - frame.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
    dt = t - frame.nwp_temp.to_numpy().reshape(-1, 96) / 30
    return np.column_stack(
        [
            p.mean(1),
            p.max(1),
            g.mean(1),
            t.mean(1),
            dg.mean(1),
            np.abs(dg).mean(1),
            dt.mean(1),
            np.abs(np.diff(g, axis=1)).sum(1) / 5,
        ]
    )


def weather(frame):
    # All 96 NWP values are available at forecast issuance.
    g = frame.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
    t = frame.nwp_temp.to_numpy().reshape(-1, 96) / 30
    phase = np.arange(96) * 2 * np.pi / 96
    smooth = np.lib.stride_tricks.sliding_window_view(
        np.pad(g, ((0, 0), (4, 4))), 9, axis=1
    ).mean(2)
    cols = [
        g,
        t,
        np.sin(phase),
        np.cos(phase),
        smooth,
        g.mean(1, keepdims=True),
        np.abs(np.diff(g, axis=1)).sum(1, keepdims=True) / 5,
        (g > 0).mean(1, keepdims=True),
    ]
    return np.stack(np.broadcast_arrays(*cols), axis=-1)


class Network(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.head = nn.Sequential(
            nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        if variant == "S1":
            self.gru = nn.GRU(8, 8, batch_first=True)

    def forward(self, x, h):
        if self.variant == "S1":
            z = self.gru(h)[1][-1]
        elif self.variant == "S2":
            z = h.mean(1)
        else:
            z = x.new_zeros((x.shape[0], 8))
        joint = torch.cat((x, z[:, None, :].expand(-1, 96, -1)), dim=-1)
        correction = self.head(joint).squeeze(-1)
        g = x[:, :, 0]
        return torch.where(g > 0, 0.82 * g + 0.1 * correction, 0.0)


def tensors(*items):
    return tuple(torch.tensor(a, dtype=torch.float32) for a in items)


def samples(train):
    parts = []
    for _, d in train.sort_values("time").groupby("site"):
        if (
            len(d) < 768
            or len(d) % 96
            or d.time.iloc[0] != d.time.iloc[0].normalize()
            or not d.time.diff().dropna().dt.total_seconds().eq(900).all()
        ):
            raise ValueError("Expected complete consecutive days per site")
        h = daily(d)
        past = np.stack([h[i - 7 : i] for i in range(7, len(h))])
        target = (d.power_mw / d.capacity_mw).to_numpy().reshape(-1, 96)[7:]
        parts.append((weather(d.iloc[672:]), past, target))
    return tensors(*(np.concatenate(a) for a in zip(*parts)))


def fit(train, variant=DEFAULT, seed=SEED):
    if variant not in {"S0", "S1", "S2"}:
        raise ValueError(variant)
    x, h, y = samples(train)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            net = Network(variant)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            rng = torch.Generator().manual_seed(seed)
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(y), generator=rng).split(BATCH):
                    opt.zero_grad()
                    loss = (net(x[idx], h[idx]) - y[idx]).abs().mean()
                    loss.backward()
                    opt.step()
        return net.eval()
    finally:
        torch.set_num_threads(threads)


@torch.inference_mode()
def predict(models, history, forecast):
    if len(history) != 672 or len(forecast) != 96:
        raise ValueError("Expected 672 history and 96 forecast rows")
    h = daily(history)[None] if models.variant != "S0" else np.zeros((1, 7, 8))
    x = weather(forecast)
    pred = (
        models(*tensors(x, h))[0].clamp(0, 1).numpy() * forecast.capacity_mw.to_numpy()
    )
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    return pred
