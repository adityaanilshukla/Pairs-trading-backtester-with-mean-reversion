"""Trading cost model: commission, slippage, borrow.

Defaults match Design.md §8.2 — Alpaca-realistic: zero commission, 5 bps
per-leg slippage, 30 bps annualized borrow on the short leg accrued daily.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CostModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    commission_per_fill: float = Field(default=0.0, ge=0.0)
    slippage_bps_per_leg: float = Field(default=5.0, ge=0.0)
    borrow_bps_annual: float = Field(default=30.0, ge=0.0)
    trading_days_per_year: int = Field(default=252, gt=0)

    def entry_or_exit_slippage(self, notional_a: float, notional_b: float) -> float:
        """Slippage paid on a fill that touches both legs.

        Both legs cross the bid-ask spread on entry and on exit; the cost
        scales with the gross notional traded.
        """
        gross = abs(notional_a) + abs(notional_b)
        return gross * self.slippage_bps_per_leg / 10_000.0

    def daily_borrow(self, short_notional: float) -> float:
        """Daily borrow charge on the short-leg dollar exposure (always non-negative)."""
        return (
            abs(short_notional) * (self.borrow_bps_annual / 10_000.0) / self.trading_days_per_year
        )
