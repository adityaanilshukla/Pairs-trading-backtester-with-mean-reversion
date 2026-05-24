from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from pairs.config import DateRange, ScanConfig, UniverseConfig


def test_universe_config_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "u.yml"
    path.write_text(
        "name: test\ntickers: [A, B, C]\ndate_range:\n  start: 2022-01-01\n  end: 2023-01-01\n"
    )
    cfg = UniverseConfig.from_yaml(path)
    assert cfg.name == "test"
    assert cfg.tickers == ("A", "B", "C")
    assert cfg.date_range.start == date(2022, 1, 1)


def test_universe_config_requires_two_tickers() -> None:
    with pytest.raises(ValidationError):
        UniverseConfig(
            name="t",
            tickers=("X",),
            date_range=DateRange(start=date(2022, 1, 1), end=date(2023, 1, 1)),
        )


def test_date_range_validates_order() -> None:
    with pytest.raises(ValidationError, match="after start"):
        DateRange(start=date(2023, 1, 1), end=date(2022, 1, 1))


def test_scan_config_defaults() -> None:
    cfg = ScanConfig()
    assert cfg.correlation_threshold == 0.7
    assert cfg.cointegration_pvalue == 0.05
    assert cfg.half_life_min_days == 2.0
    assert cfg.half_life_max_days == 30.0


def test_scan_config_validates_half_life_band() -> None:
    with pytest.raises(ValidationError, match="half_life_max_days"):
        ScanConfig(half_life_min_days=10.0, half_life_max_days=5.0)


def test_scan_config_is_frozen() -> None:
    cfg = ScanConfig()
    with pytest.raises(ValidationError):
        cfg.correlation_threshold = 0.5  # type: ignore[misc]
