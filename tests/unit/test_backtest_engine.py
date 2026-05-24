"""Engine + portfolio tests.

Property tests guard the load-bearing invariants from Design.md §11.3:
- Any opened position must eventually close (modulo end-of-data — we force-close).
- Total P&L identity: sum of trade P&L + ending unrealised = final_equity - initial_cash.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pairs.backtest.costs import CostModel
from pairs.backtest.engine import run_backtest
from pairs.backtest.portfolio import Portfolio
from pairs.core import Direction, Pair
from pairs.data.loader import PricePanel
from pairs.strategy.zscore import ZScoreConfig, ZScoreStrategy


def _make_pair(beta: float = 1.0, alpha: float = 0.0) -> Pair:
    return Pair(
        ticker_a="A",
        ticker_b="B",
        hedge_ratio=beta,
        intercept=alpha,
        half_life=10.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )


def _make_panel(close_a: np.ndarray, close_b: np.ndarray, open_a=None, open_b=None) -> PricePanel:
    idx = pd.date_range("2023-01-02", periods=len(close_a), freq="B")
    if open_a is None:
        open_a = close_a
    if open_b is None:
        open_b = close_b
    opens = pd.DataFrame({"A": open_a, "B": open_b}, index=idx)
    closes = pd.DataFrame({"A": close_a, "B": close_b}, index=idx)
    return PricePanel(opens=opens, closes=closes)


def test_pnl_identity_on_round_trip() -> None:
    """sum(closed-trade P&L net of costs) + final unrealised = final_equity - initial_cash."""
    # Spread reverts: starts high, drifts to mean, returns the long position profitable
    # when we short it at the start. Build A,B such that A-B oscillates clearly.
    n = 200
    t = np.arange(n)
    # Spread is sin-wave 5*sin(t/10) crossing 0 regularly. Set A = B + spread.
    spread = 5.0 * np.sin(t / 10.0)
    b_prices = np.full(n, 100.0)
    a_prices = b_prices + spread

    panel = _make_panel(a_prices, b_prices)
    pair = _make_pair(beta=1.0, alpha=0.0)
    strategy = ZScoreStrategy(ZScoreConfig(window=30, entry_z=1.5, exit_z=0.2))

    result = run_backtest(pair, panel, strategy, CostModel(), initial_cash=100_000.0)

    # No open position at end (force-closed by the engine).
    realised_net_pnl = sum(t.net_pnl for t in result.closed_trades)
    assert result.final_equity == pytest.approx(result.initial_cash + realised_net_pnl, rel=1e-6)


def test_positions_eventually_close() -> None:
    """No open position should remain after the engine returns."""
    rng = np.random.default_rng(0)
    n = 150
    spread = np.cumsum(rng.standard_normal(n) * 0.2)  # mean-reverting-ish on the window
    b = np.full(n, 100.0) + np.linspace(0, 5, n)
    a = b + spread
    panel = _make_panel(a, b)
    strategy = ZScoreStrategy(ZScoreConfig(window=30, entry_z=1.5, exit_z=0.3))

    result = run_backtest(_make_pair(), panel, strategy, CostModel())
    # If any trades opened, none should be left open.
    assert result.daily_snapshots["direction"].iloc[-1] == 0


def test_no_trades_on_flat_signal_path() -> None:
    """Pure-noise spread with tight z bands shouldn't trade much; HOLD-only is OK."""
    rng = np.random.default_rng(2)
    n = 100
    a = np.full(n, 100.0) + rng.standard_normal(n) * 0.01
    b = np.full(n, 100.0) + rng.standard_normal(n) * 0.01
    panel = _make_panel(a, b)
    # Entry threshold 10 means no signal will ever trigger; expect no trades.
    strategy = ZScoreStrategy(ZScoreConfig(window=30, entry_z=10.0, exit_z=0.5))
    result = run_backtest(_make_pair(), panel, strategy, CostModel())

    assert result.closed_trades == []
    # Equity stays at initial cash (no fills, no borrow charges).
    assert result.final_equity == pytest.approx(result.initial_cash)


def test_fill_timing_is_next_day_open_not_signal_day_close() -> None:
    """When a signal fires on day N, the fill price must come from day N+1's open."""
    # Build prices where the open and close differ markedly so we can detect
    # which one the engine used for fills.
    n = 80
    base = 100.0
    spread_jump_idx = 60
    a_close = np.full(n, base)
    b_close = np.full(n, base)
    # Inject a spread spike at idx 60 -> next day open is a known different value.
    a_close[spread_jump_idx] = base + 5.0
    a_open = a_close.copy()
    a_open[spread_jump_idx + 1] = base + 99.0  # tell-tale fill price if used
    panel = _make_panel(a_close, b_close, open_a=a_open, open_b=b_close)
    strategy = ZScoreStrategy(ZScoreConfig(window=30, entry_z=1.0, exit_z=0.5))

    result = run_backtest(_make_pair(), panel, strategy, CostModel())

    # Every entry fill must use the next-day open price, not the signal-day close.
    open_fills = [f for f in result.fills if f.order.target_direction != Direction.FLAT]
    # If the engine wrongly used signal-day close, the fill price would be base+5.
    # The synthetic tells use 199 (base+99) so any "right-day fill" is detectable.
    for f in open_fills:
        # The fill price must equal the open of the day after the signal:
        signal_ts = f.order.signal_time
        next_ts_idx = panel.opens.index.get_loc(pd.Timestamp(signal_ts)) + 1
        if next_ts_idx < len(panel.opens):
            expected = panel.opens["A"].iloc[next_ts_idx]
            assert f.fill_price_a == pytest.approx(expected)


def test_engine_rejects_panel_missing_pair_legs() -> None:
    idx = pd.date_range("2023-01-02", periods=10, freq="B")
    panel = PricePanel(
        opens=pd.DataFrame({"X": np.full(10, 100.0)}, index=idx),
        closes=pd.DataFrame({"X": np.full(10, 100.0)}, index=idx),
    )
    with pytest.raises(ValueError, match="missing tickers"):
        run_backtest(_make_pair(), panel, ZScoreStrategy(), CostModel())


def test_portfolio_initial_cash_must_be_positive() -> None:
    with pytest.raises(ValueError, match="initial_cash"):
        Portfolio(initial_cash=0.0, cost_model=CostModel())


def test_portfolio_blocks_double_open() -> None:
    """Engine reconciliation prevents this in practice; portfolio enforces it defensively."""
    from datetime import datetime

    from pairs.backtest.execution import Fill, Order

    p = Portfolio(initial_cash=10_000.0, cost_model=CostModel())
    order = Order(
        pair=_make_pair(),
        target_direction=Direction.LONG,
        notional_per_leg_a=1_000.0,
        signal_time=datetime(2023, 6, 1),
    )
    fill = Fill(
        order=order,
        fill_time=datetime(2023, 6, 2),
        fill_price_a=100.0,
        fill_price_b=100.0,
        units_a_delta=10.0,
        units_b_delta=-10.0,
        slippage_cost=0.0,
        commission=0.0,
    )
    p.apply_fill(fill)
    with pytest.raises(RuntimeError, match="already exists"):
        p.apply_fill(fill)
