"""Report figures. Usage: python figures.py"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight.features import build, daily_market, load
from freight.model import RateModel

ROOT = Path(__file__).parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})


def quote_signal_figure(train, final, output):
    both = pd.concat([train, final])
    corr = both.groupby(both["date"].dt.month)[["quote_signal", "distance"]].apply(
        lambda g: g["quote_signal"].corr(g["distance"], method="spearman"))
    fig, ax = plt.subplots(figsize=(6.8, 2.7), dpi=200)
    ax.bar(corr.index, corr, width=0.55, color=BLUE)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(10.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(10.6, 0.88, "to predict", color=MUTED, fontsize=8)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Spearman correlation")
    for month in (8, 11, 12):
        ax.text(month, 0.06, f"{corr[month]:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def forward_figure(train, X, output):
    fit = train["date"].dt.month <= 8
    actual = train["posted_rate"] / train["distance"]
    model = RateModel().fit(X[fit], np.log(actual[fit]))
    held = train[~fit].assign(actual=actual, predicted=np.exp(model.predict(X[~fit])))
    daily = held.groupby("date")[["actual", "predicted"]].median()
    fig, ax = plt.subplots(figsize=(6.8, 2.7), dpi=200)
    ax.plot(daily.index, daily["actual"], color=BLUE, linewidth=2, label="Actual")
    ax.plot(daily.index, daily["predicted"], color=ORANGE, linewidth=2, linestyle="--", label="Predicted")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    ax.set_ylabel("Median rate per mile ($)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    train, final = load(ROOT / "data/train_test.csv"), load(ROOT / "data/validation.csv")
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    quote_signal_figure(train, final, out / "quote_signal.png")
    forward_figure(train, build(train, daily_market(train, final)), out / "forward_test.png")


if __name__ == "__main__":
    main()
