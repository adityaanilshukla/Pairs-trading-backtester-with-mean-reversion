"""Core domain types shared across modules.

Per Design.md §4, four abstractions carry the whole system: Pair, Signal,
Position, Strategy. Only Pair is needed for M1 (the scan deliverable);
Signal/Position/Strategy land in M2.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class Pair:
    """A cointegrated pair fitted on a specific formation window.

    Frozen and time-stamped: a pair fitted on different windows is a
    different Pair. Walk-forward refits construct new Pair objects rather
    than mutating existing ones (load-bearing invariant #5).
    """

    ticker_a: str
    ticker_b: str
    hedge_ratio: float
    intercept: float
    half_life: float
    formation_start: date
    formation_end: date

    def __post_init__(self) -> None:
        if self.ticker_a == self.ticker_b:
            raise ValueError(f"Pair must have distinct tickers, got {self.ticker_a!r} twice")
        if self.formation_end <= self.formation_start:
            raise ValueError(
                f"formation_end ({self.formation_end}) must be after "
                f"formation_start ({self.formation_start})"
            )

    @property
    def symbol(self) -> str:
        return f"{self.ticker_a}/{self.ticker_b}"
