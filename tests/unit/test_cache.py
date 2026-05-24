from datetime import date
from pathlib import Path

import pandas as pd

from pairs.data.cache import cache_path, read_cached, write_cached


def test_cache_roundtrip(tmp_path: Path) -> None:
    idx = pd.date_range("2022-01-01", periods=10, freq="B")
    series = pd.Series([100.0 + i for i in range(10)], index=idx, name="JPM")
    start, end = date(2022, 1, 1), date(2022, 12, 31)

    write_cached("JPM", series, start, end, cache_dir=tmp_path)
    loaded = read_cached("JPM", start, end, cache_dir=tmp_path)

    assert loaded is not None
    pd.testing.assert_series_equal(loaded, series, check_freq=False)


def test_cache_miss_returns_none(tmp_path: Path) -> None:
    assert read_cached("NEVER_FETCHED", date(2022, 1, 1), date(2023, 1, 1), tmp_path) is None


def test_cache_path_sanitizes_separators(tmp_path: Path) -> None:
    # Some tickers contain slashes (e.g. "BRK/B"); the path should not break
    # out of the cache dir.
    p = cache_path("BRK/B", date(2022, 1, 1), date(2023, 1, 1), tmp_path)
    assert p.parent == tmp_path
    assert "/" not in p.name[: -len(".parquet")]


def test_cache_writes_to_nested_dir(tmp_path: Path) -> None:
    nested = tmp_path / "deeply" / "nested"
    idx = pd.date_range("2022-01-01", periods=3, freq="B")
    series = pd.Series([1.0, 2.0, 3.0], index=idx, name="X")
    write_cached("X", series, date(2022, 1, 1), date(2023, 1, 1), nested)
    assert nested.exists()
    loaded = read_cached("X", date(2022, 1, 1), date(2023, 1, 1), nested)
    assert loaded is not None
