"""Performance metrics computed from an equity curve and closed-trade log.

All metrics are computed on the data passed in — there is no out-of-sample
filtering at this layer. The walk-forward harness (M4) is responsible for
slicing equity curves into OOS test windows before calling in here
(Design.md §6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pairs.backtest.portfolio import ClosedTrade

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.04  # 4% annualized, per Design.md §9.1


@dataclass(frozen=True, slots=True)
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_duration_days: int
    num_trades: int
    win_rate: float
    profit_factor: float
    avg_hold_days: float


def compute_metrics(
    equity_curve: pd.Series,
    closed_trades: list[ClosedTrade],
    *,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> Metrics:
    if equity_curve.empty:
        raise ValueError("equity_curve is empty")
    if (equity_curve <= 0).any():
        raise ValueError("equity_curve contains non-positive values; cannot compute returns")

    initial = float(equity_curve.iloc[0])
    final = float(equity_curve.iloc[-1])
    total_return = (final / initial) - 1.0
    years = max(_years_between(equity_curve.index[0], equity_curve.index[-1]), 1e-9)
    cagr = ((final / initial) ** (1.0 / years) - 1.0) if final > 0 else -1.0

    returns = equity_curve.pct_change().dropna()
    sharpe = _annualized_sharpe(returns, risk_free_rate)
    sortino = _annualized_sortino(returns, risk_free_rate)
    max_dd, dd_duration = _drawdown(equity_curve)
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else math.inf if cagr > 0 else 0.0

    trade_stats = _trade_metrics(closed_trades)

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        max_drawdown_duration_days=dd_duration,
        num_trades=trade_stats.num_trades,
        win_rate=trade_stats.win_rate,
        profit_factor=trade_stats.profit_factor,
        avg_hold_days=trade_stats.avg_hold_days,
    )


# ----- helpers ------------------------------------------------------------


def _years_between(start: pd.Timestamp, end: pd.Timestamp) -> float:
    days = (end - start).days
    return days / 365.25


def _annualized_sharpe(returns: pd.Series, risk_free_annual: float) -> float:
    if returns.empty:
        return 0.0
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = returns - rf_daily
    std = float(excess.std(ddof=1))
    if std == 0 or math.isnan(std):
        return 0.0
    return float(excess.mean() / std) * math.sqrt(TRADING_DAYS_PER_YEAR)


def _annualized_sortino(returns: pd.Series, risk_free_annual: float) -> float:
    if returns.empty:
        return 0.0
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = returns - rf_daily
    downside = excess[excess < 0]
    if downside.empty:
        return math.inf if excess.mean() > 0 else 0.0
    # Population-style downside deviation (divide by n_returns, not n_downside).
    downside_dev = float(np.sqrt((downside**2).sum() / len(excess)))
    if downside_dev == 0:
        return 0.0
    return float(excess.mean() / downside_dev) * math.sqrt(TRADING_DAYS_PER_YEAR)


def _drawdown(equity_curve: pd.Series) -> tuple[float, int]:
    """Return (max drawdown as a negative fraction, longest in-drawdown stretch in days)."""
    running_peak = equity_curve.cummax()
    drawdown = (equity_curve / running_peak) - 1.0
    max_dd = float(drawdown.min()) if not drawdown.empty else 0.0

    # Longest stretch of consecutive days where equity < its running peak.
    in_dd = drawdown < 0
    if not in_dd.any():
        return 0.0, 0
    longest = 0
    current = 0
    for flag in in_dd.to_numpy():
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return max_dd, longest


@dataclass(frozen=True, slots=True)
class _TradeStats:
    num_trades: int
    win_rate: float
    profit_factor: float
    avg_hold_days: float


def _trade_metrics(trades: list[ClosedTrade]) -> _TradeStats:
    if not trades:
        return _TradeStats(num_trades=0, win_rate=0.0, profit_factor=0.0, avg_hold_days=0.0)
    pnls = [t.net_pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    win_rate = len(wins) / len(pnls)
    gross_gain = sum(wins)
    gross_loss = -sum(losses)
    if gross_loss == 0:
        profit_factor = math.inf if gross_gain > 0 else 0.0
    else:
        profit_factor = gross_gain / gross_loss
    avg_hold = sum(t.hold_days for t in trades) / len(trades)
    return _TradeStats(
        num_trades=len(trades),
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_hold_days=avg_hold,
    )
