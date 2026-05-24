"""Matplotlib figures consumed by the HTML tearsheet.

Each helper returns a Figure; the tearsheet renders it to inline SVG so the
output is a single self-contained HTML file (Design.md §9.2 — no JS).
We use the non-interactive Agg backend explicitly so plots also work in
headless CI environments.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from pairs.backtest.portfolio import ClosedTrade
from pairs.core import Direction


def equity_curve_figure(equity: pd.Series, benchmark: pd.Series | None = None) -> Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(equity.index, equity.to_numpy(), label="Strategy", linewidth=1.5)
    if benchmark is not None and not benchmark.empty:
        # Re-base benchmark to the strategy's starting equity for visual comparison.
        scale = float(equity.iloc[0]) / float(benchmark.iloc[0])
        ax.plot(
            benchmark.index,
            benchmark.to_numpy() * scale,
            label="Benchmark (rebased)",
            linewidth=1.0,
            alpha=0.7,
        )
    ax.set_title("Equity curve")
    ax.set_ylabel("Equity ($)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return fig


def zscore_figure(zscore: pd.Series, trades: list[ClosedTrade]) -> Figure:
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(zscore.index, zscore.to_numpy(), color="#1f77b4", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    for level in (2.0, -2.0):
        ax.axhline(level, color="red", linestyle="--", linewidth=0.5, alpha=0.5)
    for level in (0.5, -0.5):
        ax.axhline(level, color="green", linestyle="--", linewidth=0.5, alpha=0.5)

    for tr in trades:
        entry_color = "green" if tr.direction == Direction.LONG else "red"
        # matplotlib's axvline stub claims float, but accepts datetime/Timestamp at runtime.
        ax.axvline(
            pd.Timestamp(tr.entry_time),  # type: ignore[arg-type]
            color=entry_color,
            linestyle=":",
            alpha=0.4,
            linewidth=0.7,
        )
        ax.axvline(
            pd.Timestamp(tr.exit_time),  # type: ignore[arg-type]
            color="gray",
            linestyle=":",
            alpha=0.4,
            linewidth=0.7,
        )

    ax.set_title("Spread z-score (green = long entry, red = short entry, gray = exit)")
    ax.set_ylabel("z")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return fig


def drawdown_figure(equity: pd.Series) -> Figure:
    running_peak = equity.cummax()
    drawdown = (equity / running_peak) - 1.0
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ax.fill_between(drawdown.index, drawdown.to_numpy(), 0, color="#d62728", alpha=0.4)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return fig
