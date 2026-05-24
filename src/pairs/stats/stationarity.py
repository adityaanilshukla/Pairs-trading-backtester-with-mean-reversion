"""Stationarity diagnostics: half-life of mean reversion.

A stationary AR(1) spread has the form
    s_t = phi * s_{t-1} + e_t,    |phi| < 1.
The half-life of mean reversion is -log(2) / log(phi). Equivalently, fit
    ds_t = lambda * s_{t-1} + e_t
and half-life = -log(2) / log(1 + lambda). We use the second form because
it's the standard Ornstein-Uhlenbeck-discretized regression.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm


def half_life(spread: pd.Series) -> float:
    """Estimate the half-life of mean reversion of `spread` in periods.

    Returns +inf if the spread is non-stationary (estimated lambda >= 0,
    i.e. no mean reversion) — callers should filter on the configured
    half-life band.
    """
    s = spread.dropna()
    if len(s) < 3:
        raise ValueError(f"Need >=3 observations to estimate half-life, got {len(s)}")

    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    aligned = pd.concat([delta.rename("d"), lagged.rename("lag")], axis=1).dropna()

    design = sm.add_constant(aligned["lag"].to_numpy())
    model = sm.OLS(aligned["d"].to_numpy(), design).fit()
    lam = float(model.params[1])

    if lam >= 0:
        return math.inf
    # half-life = -log(2) / log(1 + lambda)
    decay = 1.0 + lam
    if decay <= 0:
        # over-corrects (oscillatory); treat as fast mean reversion
        return 0.0
    return float(-math.log(2.0) / math.log(decay))


def is_within_band(hl: float, min_days: float, max_days: float) -> bool:
    """Filter helper: True iff half-life is finite and within [min, max]."""
    return bool(np.isfinite(hl)) and (min_days <= hl <= max_days)
