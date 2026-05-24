from datetime import date

import numpy as np
import pandas as pd
import pytest

from pairs.core import Action, Pair
from pairs.strategy.zscore import ZScoreConfig, ZScoreStrategy


def _pair_for(ticker_a: str = "A", ticker_b: str = "B") -> Pair:
    return Pair(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        hedge_ratio=1.0,
        intercept=0.0,
        half_life=10.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )


def _frame_with_spread(spread: np.ndarray, base_price: float = 100.0) -> pd.DataFrame:
    """Build A,B price columns such that spread = A - B equals the given series."""
    idx = pd.date_range("2022-01-01", periods=len(spread), freq="B")
    a = base_price + spread + np.linspace(0, 0.0, len(spread))
    b = pd.Series(base_price, index=idx)
    return pd.DataFrame({"A": a, "B": b.to_numpy()}, index=idx)


def test_zscore_config_defaults() -> None:
    cfg = ZScoreConfig()
    assert cfg.window == 60
    assert cfg.entry_z == 2.0
    assert cfg.exit_z == 0.5


def test_zscore_config_rejects_overlapping_band() -> None:
    with pytest.raises(ValueError, match="exit_z"):
        ZScoreConfig(entry_z=1.0, exit_z=1.0)


def test_signal_is_hold_until_window_fills() -> None:
    strat = ZScoreStrategy(ZScoreConfig(window=10, entry_z=2.0, exit_z=0.5))
    prices = _frame_with_spread(np.zeros(5))
    sig = strat.generate_signal(_pair_for(), prices)
    assert sig.action is Action.HOLD
    assert sig.confidence == 0.0


def test_enter_short_when_zscore_exceeds_entry() -> None:
    # 60 bars of N(0,1) noise + a large positive spike on the last bar.
    rng = np.random.default_rng(0)
    spread = np.concatenate([rng.standard_normal(60), [10.0]])
    strat = ZScoreStrategy(ZScoreConfig(window=60, entry_z=2.0, exit_z=0.5))
    sig = strat.generate_signal(_pair_for(), _frame_with_spread(spread))
    assert sig.action is Action.ENTER_SHORT
    assert sig.zscore > 2.0


def test_enter_long_when_zscore_below_negative_entry() -> None:
    rng = np.random.default_rng(0)
    spread = np.concatenate([rng.standard_normal(60), [-10.0]])
    strat = ZScoreStrategy(ZScoreConfig(window=60, entry_z=2.0, exit_z=0.5))
    sig = strat.generate_signal(_pair_for(), _frame_with_spread(spread))
    assert sig.action is Action.ENTER_LONG
    assert sig.zscore < -2.0


def test_exit_when_zscore_inside_exit_band() -> None:
    rng = np.random.default_rng(0)
    # Tail that returns the spread to near-zero on the last bar.
    base = rng.standard_normal(60)
    base[-1] = 0.0
    strat = ZScoreStrategy(ZScoreConfig(window=60, entry_z=2.0, exit_z=0.5))
    sig = strat.generate_signal(_pair_for(), _frame_with_spread(base))
    assert sig.action is Action.EXIT
    assert abs(sig.zscore) <= 0.5


def test_hold_when_zscore_in_neutral_band() -> None:
    # Construct spread so the last z-score sits between exit_z and entry_z.
    spread = np.zeros(60)
    # Set the last value to ~1 std deviation above mean by writing a single 1.0
    # against a backdrop of zeros — z ≈ (1 - 1/60) / sample_std.
    spread[:59] = 0.0
    spread[59] = 0.0
    # Inject a moderate value so z ends up ~1.3 (between 0.5 and 2.0).
    spread = np.linspace(-1, 1, 60)
    strat = ZScoreStrategy(ZScoreConfig(window=60, entry_z=2.0, exit_z=0.5))
    sig = strat.generate_signal(_pair_for(), _frame_with_spread(spread))
    assert sig.action is Action.HOLD
    assert 0.5 < abs(sig.zscore) < 2.0


def test_zero_variance_window_emits_hold() -> None:
    spread = np.zeros(60)
    strat = ZScoreStrategy(ZScoreConfig(window=60, entry_z=2.0, exit_z=0.5))
    sig = strat.generate_signal(_pair_for(), _frame_with_spread(spread))
    assert sig.action is Action.HOLD
    assert sig.confidence == 0.0


def test_missing_leg_raises() -> None:
    strat = ZScoreStrategy()
    idx = pd.date_range("2022-01-01", periods=60, freq="B")
    prices = pd.DataFrame({"A": np.zeros(60)}, index=idx)
    with pytest.raises(ValueError, match="missing legs"):
        strat.generate_signal(_pair_for("A", "B"), prices)


def test_size_position_uses_equity_fraction() -> None:
    strat = ZScoreStrategy(ZScoreConfig(position_fraction=0.5))
    sig = ZScoreStrategy(ZScoreConfig()).generate_signal(
        _pair_for(), _frame_with_spread(np.zeros(60))
    )
    notional = strat.size_position(sig, {"equity": 100_000.0})
    assert notional == pytest.approx(50_000.0)
