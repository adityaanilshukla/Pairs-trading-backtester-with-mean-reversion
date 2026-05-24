from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from pairs.data.cache import cache_path, read_cached, write_cached


def _make_ohlc(n: int = 10, base: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "open": [base + i for i in range(n)],
            "close": [base + i + 0.5 for i in range(n)],
        },
        index=idx,
    )


def test_cache_roundtrip(tmp_path: Path) -> None:
    ohlc = _make_ohlc()
    start, end = date(2022, 1, 1), date(2022, 12, 31)

    write_cached("JPM", ohlc, start, end, cache_dir=tmp_path)
    loaded = read_cached("JPM", start, end, cache_dir=tmp_path)

    assert loaded is not None
    pd.testing.assert_frame_equal(loaded, ohlc, check_freq=False)


def test_cache_miss_returns_none(tmp_path: Path) -> None:
    assert read_cached("NEVER_FETCHED", date(2022, 1, 1), date(2023, 1, 1), tmp_path) is None


def test_cache_rejects_frame_without_required_columns(tmp_path: Path) -> None:
    bad = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.date_range("2022-01-01", periods=2))
    with pytest.raises(ValueError, match="missing required columns"):
        write_cached("X", bad, date(2022, 1, 1), date(2022, 12, 31), cache_dir=tmp_path)


def test_cache_treats_legacy_schema_as_miss(tmp_path: Path) -> None:
    # Simulate an M1-era close-only cache file: the new loader must ignore
    # it rather than crash, so first-run-after-upgrade refetches cleanly.
    tmp_path.mkdir(exist_ok=True)
    path = cache_path("LEGACY", date(2022, 1, 1), date(2022, 12, 31), tmp_path)
    idx = pd.date_range("2022-01-01", periods=3, freq="B")
    pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx).to_parquet(path)

    assert read_cached("LEGACY", date(2022, 1, 1), date(2022, 12, 31), tmp_path) is None


def test_cache_path_sanitizes_separators(tmp_path: Path) -> None:
    p = cache_path("BRK/B", date(2022, 1, 1), date(2023, 1, 1), tmp_path)
    assert p.parent == tmp_path
    assert "/" not in p.name[: -len(".parquet")]


def test_cache_writes_to_nested_dir(tmp_path: Path) -> None:
    nested = tmp_path / "deeply" / "nested"
    write_cached("X", _make_ohlc(n=3), date(2022, 1, 1), date(2023, 1, 1), nested)
    assert nested.exists()
    assert read_cached("X", date(2022, 1, 1), date(2023, 1, 1), nested) is not None
