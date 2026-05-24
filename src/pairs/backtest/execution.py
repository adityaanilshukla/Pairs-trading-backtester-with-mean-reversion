"""Fill simulation.

Daily bars + Design.md §8.2 conventions: fills happen at next day's open
(Design.md §8.2), no partial fills, no rejections. Slippage and
commission are applied at the fill price; borrow is handled in the
portfolio's per-day mark-to-market loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pairs.backtest.costs import CostModel
from pairs.core import Direction, Pair


@dataclass(frozen=True, slots=True)
class Order:
    """A request to move a pair's position to `target_direction`.

    `notional_per_leg_a` is the dollar size of leg A only on opens (FLAT ->
    LONG/SHORT). On closes (LONG/SHORT -> FLAT) it's ignored; the engine
    sources units directly from the existing Position.
    """

    pair: Pair
    target_direction: Direction
    notional_per_leg_a: float
    signal_time: datetime


@dataclass(frozen=True, slots=True)
class Fill:
    """The realised execution of an Order at next day's open."""

    order: Order
    fill_time: datetime
    fill_price_a: float
    fill_price_b: float
    units_a_delta: float
    units_b_delta: float
    slippage_cost: float
    commission: float

    @property
    def total_cost(self) -> float:
        return self.slippage_cost + self.commission


def fill_open(
    order: Order,
    fill_time: datetime,
    open_a: float,
    open_b: float,
    costs: CostModel,
) -> Fill:
    """Fill an order to OPEN a position at the given opens.

    Sign conventions in spread space:
      LONG  ⇒ long ticker_a (+ units_a), short β * ticker_b (- units_b).
      SHORT ⇒ short ticker_a (- units_a), long  β * ticker_b (+ units_b).
    """
    if order.target_direction == Direction.FLAT:
        raise ValueError("fill_open called with FLAT target; use fill_close instead.")
    if open_a <= 0 or open_b <= 0:
        raise ValueError(f"Fill prices must be positive, got open_a={open_a}, open_b={open_b}")

    notional_a = order.notional_per_leg_a
    beta = order.pair.hedge_ratio
    units_a = notional_a / open_a
    units_b = beta * notional_a / open_a  # β-neutral sizing relative to leg A
    if order.target_direction == Direction.LONG:
        units_a_signed = +units_a
        units_b_signed = -units_b
    else:  # SHORT
        units_a_signed = -units_a
        units_b_signed = +units_b

    notional_b = abs(units_b_signed) * open_b
    slippage = costs.entry_or_exit_slippage(notional_a, notional_b)
    return Fill(
        order=order,
        fill_time=fill_time,
        fill_price_a=open_a,
        fill_price_b=open_b,
        units_a_delta=units_a_signed,
        units_b_delta=units_b_signed,
        slippage_cost=slippage,
        commission=costs.commission_per_fill,
    )


def fill_close(
    order: Order,
    fill_time: datetime,
    open_a: float,
    open_b: float,
    current_units_a: float,
    current_units_b: float,
    costs: CostModel,
) -> Fill:
    """Fill an order to CLOSE the existing position at the given opens."""
    if order.target_direction != Direction.FLAT:
        raise ValueError("fill_close requires target_direction=FLAT")
    if open_a <= 0 or open_b <= 0:
        raise ValueError(f"Fill prices must be positive, got open_a={open_a}, open_b={open_b}")

    # Closing = trade the opposite of current units on each leg.
    units_a_delta = -current_units_a
    units_b_delta = -current_units_b
    notional_a = abs(units_a_delta) * open_a
    notional_b = abs(units_b_delta) * open_b
    slippage = costs.entry_or_exit_slippage(notional_a, notional_b)
    return Fill(
        order=order,
        fill_time=fill_time,
        fill_price_a=open_a,
        fill_price_b=open_b,
        units_a_delta=units_a_delta,
        units_b_delta=units_b_delta,
        slippage_cost=slippage,
        commission=costs.commission_per_fill,
    )
