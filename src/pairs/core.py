"""Core domain types shared across modules.

Per Design.md §4, four abstractions carry the whole system: Pair, Signal,
Position, Strategy. The Strategy ABC lives in `pairs.strategy.base` to
keep this module dependency-light.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import IntEnum, StrEnum


class Action(StrEnum):
    """Strategy verdict for one bar."""

    ENTER_LONG = "enter_long"
    ENTER_SHORT = "enter_short"
    EXIT = "exit"
    HOLD = "hold"


class Direction(IntEnum):
    """Position direction in spread space. SHORT = short ticker_a / long ticker_b."""

    SHORT = -1
    FLAT = 0
    LONG = 1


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


@dataclass(frozen=True, slots=True)
class Signal:
    """Strategy output for one bar. Pure function of prices + pair + params.

    `zscore` carries the spread state at decision time; `confidence` is
    available for portfolio-level sizing in M3 (currently unused).
    """

    timestamp: datetime
    pair: Pair
    zscore: float
    action: Action
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(slots=True)
class Position:
    """Open position on a spread. Mutable — lives in the portfolio, updated by fills.

    `units_a` is positive when long ticker_a, negative when short.
    `units_b` is negated by `hedge_ratio` for dollar/risk neutrality.
    `notional` is the gross dollar value of one leg at entry.
    """

    pair: Pair
    direction: Direction
    entry_time: datetime
    entry_prices: tuple[float, float]
    notional: float
    units_a: float
    units_b: float
    cumulative_borrow_cost: float = field(default=0.0)

    def __post_init__(self) -> None:
        if self.direction == Direction.FLAT:
            raise ValueError("Position must be LONG or SHORT; FLAT is represented by absence.")
        if self.notional <= 0:
            raise ValueError(f"notional must be positive, got {self.notional}")
