import math

import pandas as pd
import pytest

from pairs.stats.cointegration import (
    correlation_filter,
    engle_granger,
    find_cointegrated_pairs,
    funnel_summary,
)
from tests.fixtures.synthetic_pairs import (
    make_cointegrated_pair,
    make_independent_random_walks,
)


def test_engle_granger_detects_synthetic_cointegrated_pair() -> None:
    pair = make_cointegrated_pair(n=750, beta=2.0, alpha=10.0, kappa=0.15, seed=42)
    result = engle_granger(pair.y, pair.x)

    assert result.pvalue < 0.05, f"Should detect cointegration, got p={result.pvalue}"
    assert result.beta == pytest.approx(pair.true_beta, abs=0.05)
    assert math.isfinite(result.half_life_days)
    assert result.half_life_days == pytest.approx(pair.true_half_life, rel=0.5)


def test_engle_granger_rarely_flags_independent_random_walks() -> None:
    # 20 independent seeds; the nominal 5% false-positive rate means we
    # should see at most a couple of "cointegrated" verdicts by chance.
    false_positives = 0
    for seed in range(20):
        a, b = make_independent_random_walks(n=500, seed=seed)
        result = engle_granger(a, b)
        if result.pvalue < 0.05:
            false_positives += 1
    assert false_positives <= 3, f"Too many false positives: {false_positives}/20"


def test_engle_granger_requires_overlap() -> None:
    short = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match=">=30"):
        engle_granger(short, short * 2)


def test_correlation_filter_keeps_highly_correlated_pairs() -> None:
    # X is a strong driver; Y1 mostly follows X, Y2 is independent.
    pair = make_cointegrated_pair(n=500, beta=2.0, sigma_spread=0.2, seed=7)
    _, independent = make_independent_random_walks(n=500, seed=99)

    prices = pd.concat(
        [pair.x.rename("X"), pair.y.rename("Y1"), independent.rename("Y2")],
        axis=1,
    )
    survivors = correlation_filter(prices, threshold=0.7)
    pair_set = {tuple(sorted(p)) for p in survivors}
    assert ("X", "Y1") in pair_set
    # X vs Y2 should fail (Y2 is unrelated).
    assert ("X", "Y2") not in pair_set


def test_correlation_filter_threshold_validation() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        correlation_filter(pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 4.0]}), threshold=1.5)


def test_find_cointegrated_pairs_survivors_have_valid_pair_objects() -> None:
    pair = make_cointegrated_pair(n=750, beta=2.0, alpha=10.0, kappa=0.15, seed=3)
    _, noise = make_independent_random_walks(n=750, seed=4)
    prices = pd.concat(
        [pair.x.rename("X"), pair.y.rename("Y"), noise.rename("Z")],
        axis=1,
    )

    results = find_cointegrated_pairs(
        prices,
        correlation_threshold=0.5,
        pvalue_threshold=0.05,
        half_life_min_days=1.0,
        half_life_max_days=100.0,
    )

    assert len(results) >= 1
    found = next((p for p in results if {p.ticker_a, p.ticker_b} == {"X", "Y"}), None)
    assert found is not None, "Synthetic cointegrated pair should survive"
    assert found.hedge_ratio == pytest.approx(pair.true_beta, abs=0.1)
    assert found.formation_start == prices.index.min().date()  # type: ignore[union-attr]
    assert found.formation_end == prices.index.max().date()  # type: ignore[union-attr]


def test_find_cointegrated_pairs_empty_input() -> None:
    assert find_cointegrated_pairs(pd.DataFrame()) == []


def test_find_cointegrated_pairs_single_column_returns_empty() -> None:
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    prices = pd.DataFrame({"only": range(100)}, index=idx, dtype=float)
    assert find_cointegrated_pairs(prices) == []


def test_find_cointegrated_pairs_rejects_high_pvalue() -> None:
    a, b = make_independent_random_walks(n=500, seed=0)
    prices = pd.concat([a.rename("A"), b.rename("B")], axis=1)
    # Use a generous corr threshold so the pair reaches the cointegration stage,
    # then verify the high p-value causes rejection.
    result = find_cointegrated_pairs(prices, correlation_threshold=0.0, pvalue_threshold=0.001)
    assert result == []


def test_find_cointegrated_pairs_rejects_half_life_out_of_band() -> None:
    pair = make_cointegrated_pair(n=750, kappa=0.15, seed=42)
    prices = pd.concat([pair.x.rename("X"), pair.y.rename("Y")], axis=1)
    # Force an impossibly tight band so the pair is rejected purely on half-life.
    result = find_cointegrated_pairs(
        prices,
        correlation_threshold=0.0,
        pvalue_threshold=0.5,
        half_life_min_days=0.01,
        half_life_max_days=0.1,
    )
    assert result == []


def test_find_cointegrated_pairs_swallows_short_window() -> None:
    # 29 obs is below the engle_granger minimum (30); pairs should be dropped
    # without raising. Prices start at 1 (not 0) to keep log returns finite.
    idx = pd.date_range("2020-01-01", periods=29, freq="B")
    base = pd.Series(range(1, 30), dtype=float)
    prices = pd.DataFrame(
        {"A": base.to_numpy(), "B": (base * 2 + 1).to_numpy()},
        index=idx,
    )
    assert find_cointegrated_pairs(prices, correlation_threshold=0.0) == []


def test_correlation_filter_skips_nan_correlations() -> None:
    # A constant series has zero variance → NaN correlation with anything.
    idx = pd.date_range("2020-01-01", periods=50, freq="B")
    prices = pd.DataFrame(
        {"flat": [10.0] * 50, "rising": [10.0 + i for i in range(50)]},
        index=idx,
    )
    assert correlation_filter(prices, threshold=0.5) == []


def test_funnel_summary_counts_decrease_monotonically() -> None:
    pair = make_cointegrated_pair(n=500, seed=11)
    _, noise = make_independent_random_walks(n=500, seed=12)
    prices = pd.concat(
        [pair.x.rename("X"), pair.y.rename("Y"), noise.rename("Z")],
        axis=1,
    )

    summary = funnel_summary(prices)

    assert summary["total_candidates"] == 3
    assert summary["after_correlation"] <= summary["total_candidates"]
    assert summary["after_cointegration_and_half_life"] <= summary["after_correlation"]
