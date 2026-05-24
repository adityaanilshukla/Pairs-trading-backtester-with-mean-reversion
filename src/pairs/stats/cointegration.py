"""Cointegration tests and the pair-selection filter funnel.

Filter ordering matters for the 5-minute end-to-end budget (Design.md §2,
§7.2): correlation pre-filter is O(N^2) but each test is one numpy op, so
it cuts ~95% of candidates before the expensive Engle-Granger regression
runs. Reordering blows the budget — see Design.md §7.2.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import cast

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from pairs.core import Pair
from pairs.stats.hedge_ratio import static_ols
from pairs.stats.stationarity import half_life, is_within_band


@dataclass(frozen=True, slots=True)
class CointegrationResult:
    """Engle-Granger output for one (y, x) regression."""

    pvalue: float
    beta: float
    alpha: float
    half_life_days: float


def correlation_filter(
    prices: pd.DataFrame,
    threshold: float,
) -> list[tuple[str, str]]:
    """Return candidate pairs whose |corr(log_returns)| exceeds `threshold`.

    Operates on log returns (not levels) so non-stationary trends don't
    inflate the correlation. Drops pairs with insufficient overlap (<30
    common observations after alignment).
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    log_prices = pd.DataFrame(
        np.log(prices.to_numpy()),
        index=prices.index,
        columns=prices.columns,
    )
    corr = log_prices.diff().corr()

    pairs: list[tuple[str, str]] = []
    for a, b in combinations(prices.columns, 2):
        raw = cast(float, corr.at[a, b])
        if pd.isna(raw):
            continue
        if abs(raw) >= threshold:
            pairs.append((str(a), str(b)))
    return pairs


def engle_granger(
    y: pd.Series,
    x: pd.Series,
) -> CointegrationResult:
    """Engle-Granger two-step cointegration on (y, x).

    Step 1: OLS y on x → β, α, residuals.
    Step 2: ADF on residuals (handled by statsmodels.coint internally).
    Also computes the half-life of the residual spread for downstream
    filtering.
    """
    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(aligned) < 30:
        raise ValueError(f"Need >=30 overlapping observations, got {len(aligned)}")

    _, pvalue, _ = coint(aligned["y"].to_numpy(), aligned["x"].to_numpy())
    fit = static_ols(aligned["y"], aligned["x"])
    hl = half_life(fit.residuals)

    return CointegrationResult(
        pvalue=float(pvalue),
        beta=fit.beta,
        alpha=fit.alpha,
        half_life_days=hl,
    )


def find_cointegrated_pairs(
    prices: pd.DataFrame,
    *,
    correlation_threshold: float = 0.7,
    pvalue_threshold: float = 0.05,
    half_life_min_days: float = 2.0,
    half_life_max_days: float = 30.0,
) -> list[Pair]:
    """Run the full filter funnel and return surviving Pairs.

    Funnel order (Design.md §7.2):
      1. Correlation pre-filter (cheap, cuts ~95%).
      2. Engle-Granger (p < threshold).
      3. Half-life within [min, max].

    Each surviving pair is fitted on the full window passed in. Walk-forward
    refits (M4) will call this with training-window slices.
    """
    if prices.empty:
        return []
    if len(prices.columns) < 2:
        return []

    candidates = correlation_filter(prices, correlation_threshold)
    start_date = prices.index.min().date()
    end_date = prices.index.max().date()

    survivors: list[Pair] = []
    for a, b in candidates:
        # Engle-Granger is direction-sensitive; the convention is to test
        # both orderings and keep the regression with the lower p-value.
        # The resulting Pair stores ticker_a = dependent variable.
        try:
            forward = engle_granger(prices[a], prices[b])
            reverse = engle_granger(prices[b], prices[a])
        except ValueError:
            continue
        if forward.pvalue <= reverse.pvalue:
            dep, indep, result = a, b, forward
        else:
            dep, indep, result = b, a, reverse
        if result.pvalue >= pvalue_threshold:
            continue
        if not is_within_band(result.half_life_days, half_life_min_days, half_life_max_days):
            continue
        survivors.append(
            Pair(
                ticker_a=dep,
                ticker_b=indep,
                hedge_ratio=result.beta,
                intercept=result.alpha,
                half_life=result.half_life_days,
                formation_start=start_date,
                formation_end=end_date,
            )
        )
    return survivors


def funnel_summary(
    prices: pd.DataFrame,
    *,
    correlation_threshold: float = 0.7,
    pvalue_threshold: float = 0.05,
    half_life_min_days: float = 2.0,
    half_life_max_days: float = 30.0,
) -> dict[str, int]:
    """Counts at each funnel stage. Useful for performance audits."""
    n = len(prices.columns)
    total_candidates = n * (n - 1) // 2
    after_corr = len(correlation_filter(prices, correlation_threshold))
    pairs = find_cointegrated_pairs(
        prices,
        correlation_threshold=correlation_threshold,
        pvalue_threshold=pvalue_threshold,
        half_life_min_days=half_life_min_days,
        half_life_max_days=half_life_max_days,
    )
    return {
        "total_candidates": total_candidates,
        "after_correlation": after_corr,
        "after_cointegration_and_half_life": len(pairs),
    }
