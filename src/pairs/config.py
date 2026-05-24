"""Configuration models loaded from YAML.

Pydantic v2, strict-ish defaults: extra fields rejected, types coerced
only where unambiguous. Configs are commit-pinned and feed the run_id hash.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pairs.backtest.costs import CostModel
from pairs.strategy.zscore import ZScoreConfig


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DateRange(_StrictModel):
    start: date
    end: date

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be after start ({self.start})")
        return self


class UniverseConfig(_StrictModel):
    """A universe is just a name + ticker list + date range.

    M1 uses an inline ticker list. Later milestones can add source/filter
    specs (e.g. GICS sector resolution from a constituents file).
    """

    name: str
    tickers: tuple[str, ...] = Field(min_length=2)
    date_range: DateRange

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        with path.open("r") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)


class ScanConfig(_StrictModel):
    """Filter-funnel thresholds for `pairs scan` (Design.md §7.2)."""

    correlation_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    cointegration_pvalue: float = Field(default=0.05, gt=0.0, lt=1.0)
    half_life_min_days: float = Field(default=2.0, gt=0.0)
    half_life_max_days: float = Field(default=30.0, gt=0.0)

    @model_validator(mode="after")
    def _check_half_life_range(self) -> Self:
        if self.half_life_max_days <= self.half_life_min_days:
            raise ValueError(
                f"half_life_max_days ({self.half_life_max_days}) must exceed "
                f"half_life_min_days ({self.half_life_min_days})"
            )
        return self


class BacktestConfig(_StrictModel):
    """Combined strategy + cost config used by `pairs backtest`."""

    strategy: ZScoreConfig = Field(default_factory=ZScoreConfig)
    costs: CostModel = Field(default_factory=CostModel)

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        with path.open("r") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)
