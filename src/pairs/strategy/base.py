"""Strategy ABC — the same instance serves backtest and live trading.

Per Design.md §4.4, strategies are stateless:
all state lives in the portfolio. This is what lets `generate_signal()`
produce identical output for identical inputs whether called from the
backtest engine or the live runner.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from pairs.core import Pair, Signal


class Strategy(ABC):
    """Abstract base for any pairs-trading strategy."""

    @abstractmethod
    def generate_signal(self, pair: Pair, prices: pd.DataFrame) -> Signal:
        """Decide what to do on the bar whose close is the last row of `prices`.

        `prices` must contain columns for both legs of `pair`, indexed by
        date in chronological order. Strategies look only at history — the
        engine slices to "everything up to and including ts" before calling.
        """

    @abstractmethod
    def size_position(self, signal: Signal, portfolio_state: dict[str, Any]) -> float:
        """Return per-leg notional ($) to open for this signal.

        Called only when the signal would open a new position. `portfolio_state`
        is a dict snapshot (cash, equity, open_positions, …) — strategies may
        ignore it and use fixed sizing.
        """
