import numpy as np
import pandas as pd
import pytest

from pairs.stats.hedge_ratio import rolling_ols_beta, static_ols


def test_static_ols_recovers_known_relationship() -> None:
    rng = np.random.default_rng(0)
    x = pd.Series(rng.standard_normal(500))
    noise = pd.Series(rng.standard_normal(500) * 0.1)
    y = 2.0 + 3.0 * x + noise

    fit = static_ols(y, x)

    assert fit.beta == pytest.approx(3.0, abs=0.02)
    assert fit.alpha == pytest.approx(2.0, abs=0.02)
    assert len(fit.residuals) == 500
    # Residuals should be roughly zero-mean and have stdev ~ noise scale.
    assert abs(fit.residuals.mean()) < 0.02
    assert fit.residuals.std() == pytest.approx(0.1, abs=0.02)


def test_static_ols_drops_nans_before_fitting() -> None:
    x = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
    y = pd.Series([np.nan, 4.0, 6.0, 8.0, 10.0])
    fit = static_ols(y, x)
    # y = 2x exactly on the surviving rows (2,4), (4,8), (5,10)
    assert fit.beta == pytest.approx(2.0, abs=1e-9)
    assert fit.alpha == pytest.approx(0.0, abs=1e-9)


def test_static_ols_requires_aligned_length() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        static_ols(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0, 3.0]))


def test_static_ols_requires_two_observations() -> None:
    with pytest.raises(ValueError, match=">=2"):
        static_ols(pd.Series([1.0]), pd.Series([1.0]))


def test_rolling_ols_tracks_constant_beta() -> None:
    rng = np.random.default_rng(1)
    x = pd.Series(rng.standard_normal(300))
    y = 1.5 * x + pd.Series(rng.standard_normal(300) * 0.05)
    beta = rolling_ols_beta(y, x, window=60)

    # First window-1 entries are NaN; the rest should hover near 1.5.
    valid = beta.dropna()
    assert len(valid) == 300 - 60 + 1
    assert valid.median() == pytest.approx(1.5, abs=0.05)


def test_rolling_ols_window_validation() -> None:
    with pytest.raises(ValueError, match="window must be"):
        rolling_ols_beta(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]), window=1)


def test_rolling_ols_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        rolling_ols_beta(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0]), window=2)


def test_static_ols_requires_aligned_non_null_observations() -> None:
    # Two rows but only zero overlap after dropna → ValueError.
    x = pd.Series([1.0, np.nan, 3.0])
    y = pd.Series([np.nan, 2.0, np.nan])
    with pytest.raises(ValueError, match="non-null"):
        static_ols(y, x)
