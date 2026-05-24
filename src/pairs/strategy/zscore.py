"""Standard rolling z-score mean-reversion strategy.

Spread = price_a - beta * price_b - alpha (Pair's hedge ratio + intercept).
Z = (spread - rolling_mean) / rolling_std. Entry when |z| > entry_z (short
the spread on positive z, long on negative z). Exit when |z| <= exit_z.
"""

from __future__ import annotations

import math
from typing import Any, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pairs.core import Action, Pair, Signal
from pairs.strategy.base import Strategy


class ZScoreConfig(BaseModel):
    """Tunable parameters for the z-score strategy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window: int = Field(default=60, ge=5, description="Rolling window for z-score (bars).")
    entry_z: float = Field(default=2.0, gt=0.0, description="|z| above this opens a position.")
    exit_z: float = Field(default=0.5, ge=0.0, description="|z| below this closes a position.")
    position_fraction: float = Field(
        default=0.95,
        gt=0.0,
        le=1.0,
        description="Fraction of equity allocated per leg on entry.",
    )

    @model_validator(mode="after")
    def _check_z_band(self) -> Self:
        if self.exit_z >= self.entry_z:
            raise ValueError(
                f"exit_z ({self.exit_z}) must be strictly less than entry_z ({self.entry_z})"
            )
        return self


class ZScoreStrategy(Strategy):
    """Stateless z-score strategy. Same instance used in backtest and live."""

    def __init__(self, config: ZScoreConfig | None = None) -> None:
        self.config = config or ZScoreConfig()

    def generate_signal(self, pair: Pair, prices: pd.DataFrame) -> Signal:
        if pair.ticker_a not in prices.columns or pair.ticker_b not in prices.columns:
            raise ValueError(f"prices missing legs for {pair.symbol}: have {list(prices.columns)}")
        if len(prices) < self.config.window:
            return Signal(
                timestamp=prices.index[-1].to_pydatetime(),
                pair=pair,
                zscore=float("nan"),
                action=Action.HOLD,
                confidence=0.0,
            )

        spread = prices[pair.ticker_a] - pair.hedge_ratio * prices[pair.ticker_b] - pair.intercept
        recent = spread.iloc[-self.config.window :]
        mean = float(recent.mean())
        std = float(recent.std(ddof=1))
        ts = prices.index[-1].to_pydatetime()

        if std == 0 or math.isnan(std):
            return Signal(timestamp=ts, pair=pair, zscore=0.0, action=Action.HOLD, confidence=0.0)

        z = (float(spread.iloc[-1]) - mean) / std
        action = self._action_for_z(z)
        return Signal(timestamp=ts, pair=pair, zscore=z, action=action, confidence=1.0)

    def size_position(self, signal: Signal, portfolio_state: dict[str, Any]) -> float:
        equity = float(portfolio_state.get("equity", 0.0))
        return equity * self.config.position_fraction

    def _action_for_z(self, z: float) -> Action:
        if z >= self.config.entry_z:
            return Action.ENTER_SHORT
        if z <= -self.config.entry_z:
            return Action.ENTER_LONG
        if abs(z) <= self.config.exit_z:
            return Action.EXIT
        return Action.HOLD
