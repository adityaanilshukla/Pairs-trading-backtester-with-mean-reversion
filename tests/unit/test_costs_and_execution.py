from datetime import date, datetime

import pytest

from pairs.backtest.costs import CostModel
from pairs.backtest.execution import Order, fill_close, fill_open
from pairs.core import Direction, Pair


def _pair(beta: float = 1.0) -> Pair:
    return Pair(
        ticker_a="A",
        ticker_b="B",
        hedge_ratio=beta,
        intercept=0.0,
        half_life=10.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )


def test_cost_model_slippage_scales_with_gross_notional() -> None:
    costs = CostModel(slippage_bps_per_leg=5.0)
    # 5 bps on $20,000 total gross = $10.
    assert costs.entry_or_exit_slippage(10_000.0, 10_000.0) == pytest.approx(10.0)


def test_cost_model_daily_borrow() -> None:
    costs = CostModel(borrow_bps_annual=252.0, trading_days_per_year=252)
    # 252 bps annualized on $10k -> $252/yr -> $1/day.
    assert costs.daily_borrow(10_000.0) == pytest.approx(1.0)


def test_fill_open_long_signs_units_correctly() -> None:
    costs = CostModel()
    order = Order(
        pair=_pair(beta=2.0),
        target_direction=Direction.LONG,
        notional_per_leg_a=10_000.0,
        signal_time=datetime(2023, 6, 1),
    )
    fill = fill_open(order, datetime(2023, 6, 2), open_a=100.0, open_b=50.0, costs=costs)
    # Long spread: long A, short β * (A_notional / A_price) shares of B.
    # units_a = 10000 / 100 = +100
    # units_b = -2 * 10000 / 100 = -200
    assert fill.units_a_delta == pytest.approx(100.0)
    assert fill.units_b_delta == pytest.approx(-200.0)
    assert fill.fill_price_a == 100.0
    assert fill.fill_price_b == 50.0


def test_fill_open_short_flips_signs() -> None:
    costs = CostModel()
    order = Order(
        pair=_pair(beta=1.5),
        target_direction=Direction.SHORT,
        notional_per_leg_a=10_000.0,
        signal_time=datetime(2023, 6, 1),
    )
    fill = fill_open(order, datetime(2023, 6, 2), open_a=200.0, open_b=100.0, costs=costs)
    # units_a = -10000 / 200 = -50; units_b = +1.5 * 50 = +75.
    assert fill.units_a_delta == pytest.approx(-50.0)
    assert fill.units_b_delta == pytest.approx(75.0)


def test_fill_open_includes_slippage() -> None:
    costs = CostModel(slippage_bps_per_leg=5.0)
    order = Order(
        pair=_pair(beta=2.0),
        target_direction=Direction.LONG,
        notional_per_leg_a=10_000.0,
        signal_time=datetime(2023, 6, 1),
    )
    fill = fill_open(order, datetime(2023, 6, 2), open_a=100.0, open_b=50.0, costs=costs)
    # Leg A notional = 10,000; Leg B notional = |units_b| * price_b = 200 * 50 = 10,000.
    # Gross = 20,000 -> 5bps -> $10 slippage.
    assert fill.slippage_cost == pytest.approx(10.0)
    assert fill.total_cost == fill.slippage_cost + fill.commission


def test_fill_open_rejects_flat_target() -> None:
    order = Order(
        pair=_pair(),
        target_direction=Direction.FLAT,
        notional_per_leg_a=10_000.0,
        signal_time=datetime(2023, 6, 1),
    )
    with pytest.raises(ValueError, match="FLAT"):
        fill_open(order, datetime(2023, 6, 2), 100.0, 50.0, CostModel())


def test_fill_open_rejects_nonpositive_prices() -> None:
    order = Order(
        pair=_pair(),
        target_direction=Direction.LONG,
        notional_per_leg_a=10_000.0,
        signal_time=datetime(2023, 6, 1),
    )
    with pytest.raises(ValueError, match="positive"):
        fill_open(order, datetime(2023, 6, 2), 0.0, 50.0, CostModel())


def test_fill_close_reverses_units() -> None:
    costs = CostModel()
    order = Order(
        pair=_pair(),
        target_direction=Direction.FLAT,
        notional_per_leg_a=0.0,  # ignored on closes
        signal_time=datetime(2023, 6, 5),
    )
    fill = fill_close(
        order,
        fill_time=datetime(2023, 6, 6),
        open_a=110.0,
        open_b=55.0,
        current_units_a=100.0,
        current_units_b=-200.0,
        costs=costs,
    )
    # Closing trades the opposite of the held units.
    assert fill.units_a_delta == pytest.approx(-100.0)
    assert fill.units_b_delta == pytest.approx(200.0)


def test_fill_close_requires_flat_target() -> None:
    order = Order(
        pair=_pair(),
        target_direction=Direction.LONG,
        notional_per_leg_a=10_000.0,
        signal_time=datetime(2023, 6, 5),
    )
    with pytest.raises(ValueError, match="FLAT"):
        fill_close(order, datetime(2023, 6, 6), 100.0, 50.0, 100.0, -200.0, CostModel())
