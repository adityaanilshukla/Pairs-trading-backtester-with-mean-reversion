"""Event-driven backtest engine (single pair, M2).

Per Design.md §8.1, §4.4, §8.2:
  - Signal generation uses only close-through-ts (no look-ahead).
  - Fills happen at the next bar's open.
  - The Strategy instance is the same one a live runner would use.

The loop:
  for ts in trading_days:
    1. If there's a pending order from yesterday, fill it at today's open.
    2. Mark portfolio to today's close, accrue borrow on the short leg.
    3. Generate today's signal from closes-through-today.
    4. Reconcile signal vs current position into (maybe) a pending order.
    5. Record an equity snapshot.
After the loop, any open position is force-closed at the last close so
the final equity is fully realised (no dangling unrealized P&L).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import cast

import pandas as pd

from pairs.backtest.costs import CostModel
from pairs.backtest.execution import Fill, Order, fill_close, fill_open
from pairs.backtest.portfolio import ClosedTrade, Portfolio
from pairs.core import Action, Direction, Pair, Signal
from pairs.data.loader import PricePanel
from pairs.strategy.base import Strategy


@dataclass(slots=True)
class BacktestResult:
    """Aggregated output of a single-pair backtest run."""

    pair: Pair
    equity_curve: pd.Series
    daily_snapshots: pd.DataFrame
    closed_trades: list[ClosedTrade]
    fills: list[Fill] = field(default_factory=list)
    initial_cash: float = 0.0

    @property
    def final_equity(self) -> float:
        if self.equity_curve.empty:
            return self.initial_cash
        return float(self.equity_curve.iloc[-1])

    @property
    def total_return(self) -> float:
        return (self.final_equity / self.initial_cash) - 1.0


def run_backtest(
    pair: Pair,
    panel: PricePanel,
    strategy: Strategy,
    cost_model: CostModel,
    initial_cash: float = 100_000.0,
) -> BacktestResult:
    """Run a single-pair backtest over the full date range of `panel`.

    The caller is responsible for slicing `panel` to the desired
    out-of-sample window (the pair's formation window should not overlap).
    """
    _validate_panel_has_pair(panel, pair)

    portfolio = Portfolio(initial_cash=initial_cash, cost_model=cost_model)
    closes_a = panel.closes[pair.ticker_a]
    closes_b = panel.closes[pair.ticker_b]
    opens_a = panel.opens[pair.ticker_a]
    opens_b = panel.opens[pair.ticker_b]

    trading_days: pd.DatetimeIndex = panel.closes.index  # type: ignore[assignment]

    pending_order: Order | None = None
    fills: list[Fill] = []
    snapshots: list[dict[str, object]] = []

    for ts in trading_days:
        ts_py = ts.to_pydatetime()

        # 1. Fill any pending order from yesterday at today's open.
        if pending_order is not None:
            fill = _execute(
                pending_order,
                ts_py,
                cast(float, opens_a.at[ts]),
                cast(float, opens_b.at[ts]),
                portfolio,
                cost_model,
            )
            portfolio.apply_fill(fill)
            fills.append(fill)
            pending_order = None

        # 2. Mark to today's close + accrue borrow on the short leg.
        portfolio.mark(cast(float, closes_a.at[ts]), cast(float, closes_b.at[ts]))
        portfolio.accrue_borrow()

        # 3. Generate today's signal.
        closes_through_today = panel.closes.loc[:ts, [pair.ticker_a, pair.ticker_b]]
        signal = strategy.generate_signal(pair, closes_through_today)

        # 4. Reconcile -> order queued for tomorrow's open.
        pending_order = _reconcile(signal, portfolio, strategy)

        # 5. Snapshot equity at end of day.
        snapshots.append(
            {
                "ts": ts,
                "cash": portfolio.cash,
                "equity": portfolio.equity,
                "zscore": float(signal.zscore),
                "direction": int(
                    portfolio.position.direction if portfolio.position else Direction.FLAT
                ),
            }
        )

    # End-of-backtest: force-close any open position at the last close.
    if portfolio.position is not None:
        last_ts = trading_days[-1].to_pydatetime()
        close_order = Order(
            pair=pair,
            target_direction=Direction.FLAT,
            notional_per_leg_a=0.0,
            signal_time=last_ts,
        )
        fill = fill_close(
            close_order,
            fill_time=last_ts,
            open_a=float(closes_a.iloc[-1]),
            open_b=float(closes_b.iloc[-1]),
            current_units_a=portfolio.position.units_a,
            current_units_b=portfolio.position.units_b,
            costs=cost_model,
        )
        portfolio.apply_fill(fill)
        fills.append(fill)
        # Update the last snapshot's equity to reflect realised P&L.
        snapshots[-1]["equity"] = portfolio.equity

    snap_df = pd.DataFrame(snapshots).set_index("ts")
    equity_curve = snap_df["equity"].rename("equity")
    return BacktestResult(
        pair=pair,
        equity_curve=equity_curve,
        daily_snapshots=snap_df,
        closed_trades=list(portfolio.closed_trades),
        fills=fills,
        initial_cash=initial_cash,
    )


def _validate_panel_has_pair(panel: PricePanel, pair: Pair) -> None:
    missing = [t for t in (pair.ticker_a, pair.ticker_b) if t not in panel.closes.columns]
    if missing:
        raise ValueError(f"PricePanel missing tickers for pair {pair.symbol}: {missing}")


def _reconcile(signal: Signal, portfolio: Portfolio, strategy: Strategy) -> Order | None:
    """Translate a Signal + current position into (maybe) an Order."""
    if signal.action == Action.HOLD:
        return None
    if signal.action == Action.EXIT:
        if portfolio.position is None:
            return None
        return Order(
            pair=signal.pair,
            target_direction=Direction.FLAT,
            notional_per_leg_a=0.0,
            signal_time=signal.timestamp,
        )
    # ENTER_LONG / ENTER_SHORT — only act when flat (no reversal in one step).
    if portfolio.position is not None:
        return None
    target = Direction.LONG if signal.action == Action.ENTER_LONG else Direction.SHORT
    notional = strategy.size_position(signal, portfolio.snapshot())
    if notional <= 0:
        return None
    return Order(
        pair=signal.pair,
        target_direction=target,
        notional_per_leg_a=notional,
        signal_time=signal.timestamp,
    )


def _execute(
    order: Order,
    fill_time: datetime,
    open_a: float,
    open_b: float,
    portfolio: Portfolio,
    cost_model: CostModel,
) -> Fill:
    if order.target_direction == Direction.FLAT:
        if portfolio.position is None:
            raise RuntimeError("Pending close-order but portfolio is already flat")
        return fill_close(
            order,
            fill_time,
            open_a,
            open_b,
            portfolio.position.units_a,
            portfolio.position.units_b,
            cost_model,
        )
    return fill_open(order, fill_time, open_a, open_b, cost_model)
