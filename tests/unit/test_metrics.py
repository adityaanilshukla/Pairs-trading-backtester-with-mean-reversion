import math
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from pairs.backtest.portfolio import ClosedTrade
from pairs.core import Direction, Pair
from pairs.reporting.metrics import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    Metrics,
    compute_metrics,
)


def _equity_curve(returns: np.ndarray, initial: float = 100_000.0) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=len(returns) + 1, freq="B")
    equity = np.empty(len(returns) + 1)
    equity[0] = initial
    for i, r in enumerate(returns, start=1):
        equity[i] = equity[i - 1] * (1.0 + r)
    return pd.Series(equity, index=idx, name="equity")


def _trade(pnl: float = 100.0, hold_days: int = 5, entry_cost: float = 0.0) -> ClosedTrade:
    pair = Pair(
        ticker_a="A",
        ticker_b="B",
        hedge_ratio=1.0,
        intercept=0.0,
        half_life=5.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )
    return ClosedTrade(
        pair=pair,
        direction=Direction.LONG,
        entry_time=datetime(2023, 6, 1),
        exit_time=datetime(2023, 6, 1 + hold_days),
        entry_prices=(100.0, 100.0),
        exit_prices=(101.0, 100.0),
        units_a=100.0,
        units_b=-100.0,
        pnl=pnl,
        entry_cost=entry_cost,
        exit_cost=0.0,
        borrow_cost=0.0,
    )


def test_total_return_and_cagr_for_known_growth() -> None:
    # 252 daily returns of exactly 1% each compound to (1.01)^252.
    equity = _equity_curve(np.full(252, 0.01))
    metrics = compute_metrics(equity, closed_trades=[])
    expected_total = (1.01**252) - 1.0
    assert metrics.total_return == pytest.approx(expected_total, rel=1e-6)
    # CAGR over ~365 days of 252 business days should be roughly the same magnitude.
    assert metrics.cagr > 0


def test_sharpe_zero_when_returns_flat_and_no_risk_free() -> None:
    # With rf>0 and flat returns, Sortino is negative (every day "underperforms"
    # the risk-free rate). Set rf=0 to assert the cleaner Sharpe=Sortino=0 case.
    equity = _equity_curve(np.zeros(60))
    metrics = compute_metrics(equity, closed_trades=[], risk_free_rate=0.0)
    assert metrics.sharpe == 0.0
    assert metrics.sortino == 0.0


def test_sharpe_matches_manual_calculation() -> None:
    # Constant excess return r each day -> Sharpe = (r / 0) which is undefined,
    # so add a small symmetric noise around a positive mean.
    rng = np.random.default_rng(7)
    returns = 0.001 + rng.standard_normal(252) * 0.005  # mean 10bps, vol 50bps/day
    equity = _equity_curve(returns)
    metrics = compute_metrics(equity, closed_trades=[], risk_free_rate=0.0)
    daily_excess = pd.Series(returns)
    expected_sharpe = (
        daily_excess.mean() / daily_excess.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
    )
    assert metrics.sharpe == pytest.approx(expected_sharpe, rel=1e-6)


def test_max_drawdown_and_duration() -> None:
    # Up 10% then down 20% then flat — max DD = -0.20/1.10 ≈ -0.1818.
    equity = pd.Series(
        [100.0, 110.0, 110.0, 88.0, 88.0, 88.0],
        index=pd.date_range("2020-01-01", periods=6, freq="B"),
    )
    metrics = compute_metrics(equity, closed_trades=[])
    assert metrics.max_drawdown == pytest.approx((88.0 / 110.0) - 1.0, rel=1e-6)
    assert metrics.max_drawdown_duration_days == 3


def test_calmar_finite_when_drawdown_exists() -> None:
    equity = pd.Series(
        [100.0, 110.0, 80.0, 90.0, 120.0],
        index=pd.date_range("2020-01-01", periods=5, freq="B"),
    )
    metrics = compute_metrics(equity, closed_trades=[])
    assert math.isfinite(metrics.calmar)
    assert metrics.calmar > 0  # net positive return with a drawdown


def test_no_trades_yields_zeroed_trade_metrics() -> None:
    equity = _equity_curve(np.zeros(10))
    metrics = compute_metrics(equity, closed_trades=[])
    assert metrics.num_trades == 0
    assert metrics.win_rate == 0
    assert metrics.profit_factor == 0
    assert metrics.avg_hold_days == 0


def test_trade_metrics_with_mixed_wins_losses() -> None:
    trades = [
        _trade(pnl=200, hold_days=4),
        _trade(pnl=-100, hold_days=2),
        _trade(pnl=50, hold_days=3),
    ]
    equity = _equity_curve(np.zeros(5))
    metrics = compute_metrics(equity, closed_trades=trades)
    assert metrics.num_trades == 3
    assert metrics.win_rate == pytest.approx(2 / 3)
    assert metrics.profit_factor == pytest.approx(250 / 100, rel=1e-6)
    assert metrics.avg_hold_days == pytest.approx(3.0)


def test_profit_factor_infinite_when_no_losses() -> None:
    trades = [_trade(pnl=200), _trade(pnl=100)]
    equity = _equity_curve(np.zeros(5))
    metrics = compute_metrics(equity, closed_trades=trades)
    assert math.isinf(metrics.profit_factor)


def test_empty_equity_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_metrics(pd.Series([], dtype=float), closed_trades=[])


def test_non_positive_equity_raises() -> None:
    eq = pd.Series([100.0, -50.0], index=pd.date_range("2020-01-01", periods=2, freq="B"))
    with pytest.raises(ValueError, match="non-positive"):
        compute_metrics(eq, closed_trades=[])


def test_default_risk_free_rate_constant() -> None:
    assert DEFAULT_RISK_FREE_RATE == 0.04


def test_metrics_dataclass_is_frozen() -> None:
    m = Metrics(
        total_return=0.1,
        cagr=0.05,
        sharpe=1.0,
        sortino=1.2,
        calmar=0.5,
        max_drawdown=-0.1,
        max_drawdown_duration_days=10,
        num_trades=3,
        win_rate=0.67,
        profit_factor=2.5,
        avg_hold_days=4.0,
    )
    with pytest.raises((AttributeError, TypeError)):
        m.sharpe = 2.0  # type: ignore[misc]
