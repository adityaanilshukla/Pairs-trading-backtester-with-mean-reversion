"""Disk cache for fetched OHLC price data.

One parquet per (ticker, start, end) tuple, with `open` and `close` columns.
M2 requires opens for next-day-open fills (Design.md §8.2); the M1
close-only schema is gone. Stale close-only cache files (if any exist from
an earlier run) are treated as cache misses so the loader re-fetches.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path("data/cache")

_REQUIRED_COLUMNS = {"open", "close"}


def cache_path(ticker: str, start: date, end: date, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    safe_ticker = ticker.replace("/", "_").replace(":", "_")
    return cache_dir / f"{safe_ticker}_{start.isoformat()}_{end.isoformat()}.parquet"


def read_cached(
    ticker: str,
    start: date,
    end: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> pd.DataFrame | None:
    """Return cached OHLC frame for `ticker`, or None if missing/incompatible.

    Frames that don't carry both `open` and `close` columns (e.g. legacy
    close-only files from M1) are treated as cache misses.
    """
    path = cache_path(ticker, start, end, cache_dir)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if not _REQUIRED_COLUMNS.issubset(df.columns):
        return None
    return df[["open", "close"]]


def write_cached(
    ticker: str,
    ohlc: pd.DataFrame,
    start: date,
    end: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> None:
    """Persist OHLC frame. `ohlc` must have `open` and `close` columns."""
    missing = _REQUIRED_COLUMNS - set(ohlc.columns)
    if missing:
        raise ValueError(f"ohlc is missing required columns: {sorted(missing)}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(ticker, start, end, cache_dir)
    ohlc[["open", "close"]].to_parquet(path)
