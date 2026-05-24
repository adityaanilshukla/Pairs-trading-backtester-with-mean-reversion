from datetime import date

import pytest

from pairs.core import Pair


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
