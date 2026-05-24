"""Hedge ratio estimation via OLS.

Static OLS for one-shot fits (e.g. inside the cointegration test), rolling
OLS for time-varying β when forming a spread from price history. Design.md
§14 picks rolling OLS over Kalman for v1 — simpler, well-understood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True, slots=True)
class OLSFit:
    """Result of a single OLS regression of y on x: y = alpha + beta * x + e."""

    beta: float
    alpha: float
    residuals: pd.Series


def static_ols(y: pd.Series, x: pd.Series) -> OLSFit:
    """Fit y = alpha + beta * x + e on aligned, non-null observations."""
    if len(y) != len(x):
        raise ValueError(f"y and x length mismatch: {len(y)} vs {len(x)}")
    if len(y) < 2:
        raise ValueError(f"Need >=2 observations, got {len(y)}")

    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(aligned) < 2:
        raise ValueError(f"Need >=2 non-null observations, got {len(aligned)}")

    design = sm.add_constant(aligned["x"].to_numpy())
    model = sm.OLS(aligned["y"].to_numpy(), design).fit()
    alpha = float(model.params[0])
    beta = float(model.params[1])
    residuals = pd.Series(
        aligned["y"].to_numpy() - (alpha + beta * aligned["x"].to_numpy()),
        index=aligned.index,
        name="residual",
    )
    return OLSFit(beta=beta, alpha=alpha, residuals=residuals)


def rolling_ols_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    """Rolling-window OLS slope of y on x.

    Returns a Series indexed like y/x; entries before the window fills are
    NaN. Uses closed-form (Cov / Var) — equivalent to OLS slope, faster and
    numerically stable enough for daily-bar data.
    """
    if window < 2:
        raise ValueError(f"window must be >=2, got {window}")
    if len(y) != len(x):
        raise ValueError(f"y and x length mismatch: {len(y)} vs {len(x)}")

    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1)
    cov = aligned["y"].rolling(window).cov(aligned["x"])
    var = aligned["x"].rolling(window).var()
    beta = cov / var
    return beta.rename("beta").replace([np.inf, -np.inf], np.nan)
