import math

import numpy as np
import pandas as pd
import pytest

from pairs.stats.stationarity import half_life, is_within_band
from tests.fixtures.synthetic_pairs import ou_process, random_walk


def test_half_life_recovers_known_ou_parameter() -> None:
    # True half-life = log(2)/kappa = log(2)/0.1 ~= 6.93
    kappa = 0.1
    rng = np.random.default_rng(0)
    spread = ou_process(2000, kappa=kappa, sigma=1.0, mu=0.0, x0=0.0, rng=rng)
    hl = half_life(pd.Series(spread))

    expected = math.log(2.0) / kappa
    # Tolerance: estimator has finite-sample bias, but should be within ~25%.
    assert hl == pytest.approx(expected, rel=0.25)


def test_half_life_of_random_walk_is_large_or_infinite() -> None:
    # A pure random walk has no real mean reversion, but finite-sample
    # noise can yield a slightly negative lambda → very large (but finite)
    # half-life. The filter band (default 2-30 days) rejects these either
    # way; what matters is that the estimate is far above any realistic band.
    rng = np.random.default_rng(0)
    rw = random_walk(2000, sigma=1.0, x0=0.0, rng=rng)
    hl = half_life(pd.Series(rw))
    assert math.isinf(hl) or hl > 100.0


def test_half_life_requires_enough_observations() -> None:
    with pytest.raises(ValueError, match=">=3"):
        half_life(pd.Series([1.0, 2.0]))


def test_is_within_band() -> None:
    assert is_within_band(5.0, 2.0, 30.0) is True
    assert is_within_band(1.0, 2.0, 30.0) is False
    assert is_within_band(50.0, 2.0, 30.0) is False
    assert is_within_band(math.inf, 2.0, 30.0) is False


def test_half_life_returns_infinity_for_explosive_process() -> None:
    # x_{t+1} = 1.1 * x_t is explosive (phi > 1), so estimated lambda >= 0
    # and the function returns +inf (no mean reversion at all).
    n = 200
    x = [1.0]
    for _ in range(n - 1):
        x.append(x[-1] * 1.1)
    assert math.isinf(half_life(pd.Series(x)))


def test_half_life_zero_when_estimator_over_corrects() -> None:
    # A perfectly oscillating series ( +1, -1, +1, ... ) produces an AR(1)
    # coefficient of -1, so 1 + lambda <= 0 — the function treats this as
    # extremely fast mean reversion (half-life ~ 0 periods).
    s = pd.Series([1.0 if i % 2 == 0 else -1.0 for i in range(50)])
    assert half_life(s) == 0.0
