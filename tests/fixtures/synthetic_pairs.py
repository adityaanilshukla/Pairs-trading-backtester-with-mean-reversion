"""Generators for known-property synthetic price series.

The whole point is: if our cointegration test can't recognize a pair we
*built* to be cointegrated, the test is broken. Conversely, if it flags
independent random walks as cointegrated more often than the nominal alpha,
something is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticPair:
    y: pd.Series
    x: pd.Series
    true_beta: float
    true_alpha: float
    true_half_life: float


def ou_process(
    n: int,
    kappa: float,
    sigma: float,
    mu: float = 0.0,
    x0: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Exact discretization of an Ornstein-Uhlenbeck process.

    dx_t = kappa * (mu - x_t) dt + sigma dW_t,    dt=1.
    Half-life = log(2) / kappa.
    """
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    rng = rng if rng is not None else np.random.default_rng()
    decay = np.exp(-kappa)
    innov_std = sigma * np.sqrt((1 - np.exp(-2 * kappa)) / (2 * kappa))
    z = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = x0 if x0 is not None else mu
    for i in range(1, n):
        x[i] = mu + decay * (x[i - 1] - mu) + innov_std * z[i]
    return x


def random_walk(
    n: int,
    sigma: float = 1.0,
    x0: float = 100.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    steps = rng.standard_normal(n) * sigma
    return x0 + np.cumsum(steps)


def make_cointegrated_pair(
    n: int = 500,
    beta: float = 2.0,
    alpha: float = 10.0,
    kappa: float = 0.1,
    sigma_x: float = 1.0,
    sigma_spread: float = 0.5,
    seed: int = 0,
) -> SyntheticPair:
    """Build (y, x) where y = alpha + beta * x + spread, spread is OU.

    The OU half-life of the spread is log(2)/kappa, which is the property
    cointegration tests should be able to recover.
    """
    rng = np.random.default_rng(seed)
    x_vals = random_walk(n, sigma=sigma_x, x0=100.0, rng=rng)
    spread = ou_process(n, kappa=kappa, sigma=sigma_spread, mu=0.0, x0=0.0, rng=rng)
    y_vals = alpha + beta * x_vals + spread

    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return SyntheticPair(
        y=pd.Series(y_vals, index=idx, name="Y"),
        x=pd.Series(x_vals, index=idx, name="X"),
        true_beta=beta,
        true_alpha=alpha,
        true_half_life=float(np.log(2.0) / kappa),
    )


def make_independent_random_walks(
    n: int = 500,
    sigma: float = 1.0,
    seed: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """Two independent random walks — should NOT be cointegrated."""
    rng = np.random.default_rng(seed)
    a = random_walk(n, sigma=sigma, x0=100.0, rng=rng)
    b = random_walk(n, sigma=sigma, x0=100.0, rng=rng)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return (
        pd.Series(a, index=idx, name="A"),
        pd.Series(b, index=idx, name="B"),
    )
