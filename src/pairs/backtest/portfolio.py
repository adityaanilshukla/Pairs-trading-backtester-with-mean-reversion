"""Single-pair portfolio for M2.

Tracks cash, the open Position (if any), and the closed-trade journal.
Designed so the M3 multi-pair extension can subclass or compose without
changing the engine.

Invariant: Portfolio is the *only* place mutable state lives. The Strategy
is stateless and the engine is stateless across calls; reconstructing
final equity from `closed_trades` plus the open position's unrealized P&L
must agree with `equity` (Design.md §11.3 — total P&L identity).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pairs.backtest.costs import CostModel
from pairs.backtest.execution import Fill
from pairs.core import Direction, Pair, Position


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    """Realised round-trip on a pair."""

    pair: Pair
    direction: Direction
    entry_time: datetime
    exit_time: datetime
    entry_prices: tuple[float, float]
    exit_prices: tuple[float, float]
    units_a: float
    units_b: float
    pnl: float
    entry_cost: float
    exit_cost: float
    borrow_cost: float

    @property
    def hold_days(self) -> int:
        return (self.exit_time.date() - self.entry_time.date()).days

    @property
    def net_pnl(self) -> float:
        return self.pnl - self.entry_cost - self.exit_cost - self.borrow_cost


@dataclass(slots=True)
class Portfolio:
    """Cash + at-most-one open Position + closed-trade log."""

    initial_cash: float
    cost_model: CostModel
    cash: float = field(init=False)
    position: Position | None = field(init=False, default=None)
    closed_trades: list[ClosedTrade] = field(init=False, default_factory=list)
    _last_mark_a: float = field(init=False, default=0.0)
    _last_mark_b: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        if self.initial_cash <= 0:
            raise ValueError(f"initial_cash must be positive, got {self.initial_cash}")
        self.cash = self.initial_cash

    # ----- read-only views -----------------------------------------------

    @property
    def equity(self) -> float:
        """Cash plus mark-to-market value of the open position (if any)."""
        if self.position is None:
            return self.cash
        return self.cash + self._position_value(self._last_mark_a, self._last_mark_b)

    @property
    def is_flat(self) -> bool:
        return self.position is None

    def snapshot(self) -> dict[str, Any]:
        """Lightweight read-only state for the strategy's sizing decision."""
        return {
            "cash": self.cash,
            "equity": self.equity,
            "direction": self.position.direction if self.position else Direction.FLAT,
        }

    # ----- mutating operations -------------------------------------------

    def mark(self, close_a: float, close_b: float) -> None:
        """Update the marks used by `equity` (no cash effect)."""
        self._last_mark_a = close_a
        self._last_mark_b = close_b

    def accrue_borrow(self) -> None:
        """Charge daily borrow on the short leg of the current position."""
        if self.position is None:
            return
        short_notional = self._short_notional(self._last_mark_a, self._last_mark_b)
        cost = self.cost_model.daily_borrow(short_notional)
        self.cash -= cost
        self.position.cumulative_borrow_cost += cost

    def apply_fill(self, fill: Fill) -> None:
        """Apply a fill: open, close, or (forbidden) reverse."""
        target = fill.order.target_direction
        if target == Direction.FLAT:
            self._apply_close(fill)
        else:
            self._apply_open(fill, target)

    # ----- helpers --------------------------------------------------------

    def _apply_open(self, fill: Fill, target: Direction) -> None:
        if self.position is not None:
            raise RuntimeError("Cannot open: a position already exists. Close it first.")
        self.cash -= (
            fill.units_a_delta * fill.fill_price_a
            + fill.units_b_delta * fill.fill_price_b
            + fill.total_cost
        )
        self.position = Position(
            pair=fill.order.pair,
            direction=target,
            entry_time=fill.fill_time,
            entry_prices=(fill.fill_price_a, fill.fill_price_b),
            notional=fill.order.notional_per_leg_a,
            units_a=fill.units_a_delta,
            units_b=fill.units_b_delta,
        )

    def _apply_close(self, fill: Fill) -> None:
        if self.position is None:
            raise RuntimeError("Cannot close: no open position.")
        self.cash -= (
            fill.units_a_delta * fill.fill_price_a
            + fill.units_b_delta * fill.fill_price_b
            + fill.total_cost
        )
        pos = self.position
        # Realised P&L on the spread (gross of round-trip costs).
        gross_pnl = pos.units_a * (fill.fill_price_a - pos.entry_prices[0]) + pos.units_b * (
            fill.fill_price_b - pos.entry_prices[1]
        )
        # Reconstruct entry cost from the entry slippage formula (commission included).
        entry_notional_a = abs(pos.units_a) * pos.entry_prices[0]
        entry_notional_b = abs(pos.units_b) * pos.entry_prices[1]
        entry_cost = (
            self.cost_model.entry_or_exit_slippage(entry_notional_a, entry_notional_b)
            + self.cost_model.commission_per_fill
        )

        self.closed_trades.append(
            ClosedTrade(
                pair=pos.pair,
                direction=pos.direction,
                entry_time=pos.entry_time,
                exit_time=fill.fill_time,
                entry_prices=pos.entry_prices,
                exit_prices=(fill.fill_price_a, fill.fill_price_b),
                units_a=pos.units_a,
                units_b=pos.units_b,
                pnl=gross_pnl,
                entry_cost=entry_cost,
                exit_cost=fill.total_cost,
                borrow_cost=pos.cumulative_borrow_cost,
            )
        )
        self.position = None

    def _position_value(self, mark_a: float, mark_b: float) -> float:
        if self.position is None:
            return 0.0
        pos = self.position
        return (
            pos.units_a * mark_a
            + pos.units_b * mark_b
            - (pos.units_a * pos.entry_prices[0] + pos.units_b * pos.entry_prices[1])
        )

    def _short_notional(self, mark_a: float, mark_b: float) -> float:
        if self.position is None:
            return 0.0
        pos = self.position
        # The short leg is whichever side has negative units.
        short_a = -pos.units_a * mark_a if pos.units_a < 0 else 0.0
        short_b = -pos.units_b * mark_b if pos.units_b < 0 else 0.0
        return short_a + short_b
