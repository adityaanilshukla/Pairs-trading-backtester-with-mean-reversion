from datetime import date, datetime

import pytest

from pairs.core import Action, Direction, Pair, Position, Signal


def _sample_pair() -> Pair:
    return Pair(
        ticker_a="JPM",
        ticker_b="GS",
        hedge_ratio=1.5,
        intercept=0.1,
        half_life=10.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )


def test_pair_symbol() -> None:
    p = Pair(
        ticker_a="JPM",
        ticker_b="GS",
        hedge_ratio=1.5,
        intercept=0.1,
        half_life=10.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )
    assert p.symbol == "JPM/GS"


def test_pair_rejects_same_ticker() -> None:
    with pytest.raises(ValueError, match="distinct tickers"):
        Pair(
            ticker_a="JPM",
            ticker_b="JPM",
            hedge_ratio=1.0,
            intercept=0.0,
            half_life=5.0,
            formation_start=date(2022, 1, 1),
            formation_end=date(2023, 1, 1),
        )


def test_pair_rejects_inverted_dates() -> None:
    with pytest.raises(ValueError, match="formation_end"):
        Pair(
            ticker_a="JPM",
            ticker_b="GS",
            hedge_ratio=1.0,
            intercept=0.0,
            half_life=5.0,
            formation_start=date(2023, 1, 1),
            formation_end=date(2022, 1, 1),
        )


def test_pair_is_frozen() -> None:
    p = Pair(
        ticker_a="A",
        ticker_b="B",
        hedge_ratio=1.0,
        intercept=0.0,
        half_life=5.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )
    with pytest.raises((AttributeError, TypeError)):
        p.hedge_ratio = 2.0  # type: ignore[misc]


def test_signal_construction() -> None:
    sig = Signal(
        timestamp=datetime(2023, 6, 1),
        pair=_sample_pair(),
        zscore=2.5,
        action=Action.ENTER_SHORT,
    )
    assert sig.action is Action.ENTER_SHORT
    assert sig.confidence == 1.0


def test_signal_rejects_invalid_confidence() -> None:
    with pytest.raises(ValueError, match="confidence"):
        Signal(
            timestamp=datetime(2023, 6, 1),
            pair=_sample_pair(),
            zscore=0.0,
            action=Action.HOLD,
            confidence=1.5,
        )


def test_signal_is_frozen() -> None:
    sig = Signal(
        timestamp=datetime(2023, 6, 1),
        pair=_sample_pair(),
        zscore=0.0,
        action=Action.HOLD,
    )
    with pytest.raises((AttributeError, TypeError)):
        sig.zscore = 1.0  # type: ignore[misc]


def test_position_construction() -> None:
    pos = Position(
        pair=_sample_pair(),
        direction=Direction.LONG,
        entry_time=datetime(2023, 6, 1),
        entry_prices=(100.0, 50.0),
        notional=10_000.0,
        units_a=100.0,
        units_b=-300.0,
    )
    assert pos.direction == Direction.LONG
    assert pos.cumulative_borrow_cost == 0.0


def test_position_rejects_flat_direction() -> None:
    with pytest.raises(ValueError, match="FLAT"):
        Position(
            pair=_sample_pair(),
            direction=Direction.FLAT,
            entry_time=datetime(2023, 6, 1),
            entry_prices=(100.0, 50.0),
            notional=10_000.0,
            units_a=0.0,
            units_b=0.0,
        )


def test_position_rejects_nonpositive_notional() -> None:
    with pytest.raises(ValueError, match="notional"):
        Position(
            pair=_sample_pair(),
            direction=Direction.LONG,
            entry_time=datetime(2023, 6, 1),
            entry_prices=(100.0, 50.0),
            notional=0.0,
            units_a=100.0,
            units_b=-300.0,
        )


def test_position_is_mutable() -> None:
    pos = Position(
        pair=_sample_pair(),
        direction=Direction.LONG,
        entry_time=datetime(2023, 6, 1),
        entry_prices=(100.0, 50.0),
        notional=10_000.0,
        units_a=100.0,
        units_b=-300.0,
    )
    pos.cumulative_borrow_cost += 5.0
    assert pos.cumulative_borrow_cost == 5.0
