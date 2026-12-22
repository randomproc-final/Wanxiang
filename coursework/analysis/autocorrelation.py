"""Inspect power autocorrelation on January–November training observations."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.data, parse_dates=["time"])
    data = data.loc[data.time < "2025-11-30"].sort_values(["site", "time"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    rows = []
    for ax, (site, frame) in zip(axes, data.groupby("site"), strict=True):
        assert frame.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        power = frame.power_mw / frame.capacity_mw
        slot = frame.time.dt.hour * 4 + frame.time.dt.minute // 15
        residual = power - power.groupby(slot).transform("mean")
        for label, series in [("Raw power", power), ("Slot-demeaned", residual)]:
            lags = [1, *range(4, 193, 4)]
            correlations = [series.autocorr(lag) for lag in lags]
            ax.plot(lags, correlations, label=label, linewidth=1.5)
            for lag, correlation in zip(lags, correlations):
                if lag in {1, 96, 192}:
                    rows.append((site, label, lag, correlation))
        ax.set(title=f"Site {site}", xlabel="Lag (15-minute steps)")
        ax.axhline(0, color="gray", linewidth=.6)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Sample autocorrelation")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "acf.pdf", bbox_inches="tight")
    pd.DataFrame(rows, columns=["site", "series", "lag", "acf"]).to_csv(
        args.output / "acf.csv", index=False
    )


if __name__ == "__main__":
    main()
