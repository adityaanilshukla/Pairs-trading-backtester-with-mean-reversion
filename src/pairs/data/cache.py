"""Disk cache for fetched price data.

One parquet per (ticker, start, end) tuple. Self-documenting filenames mean
no hash bookkeeping is needed for M1; we can swap to a smarter range-merging
cache later without changing call sites.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path("data/cache")


def cache_path(ticker: str, start: date, end: date, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    safe_ticker = ticker.replace("/", "_").replace(":", "_")
    return cache_dir / f"{safe_ticker}_{start.isoformat()}_{end.isoformat()}.parquet"


def read_cached(
    ticker: str,
    start: date,
    end: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> pd.Series | None:
    path = cache_path(ticker, start, end, cache_dir)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return df["close"].rename(ticker)


def write_cached(
    ticker: str,
    prices: pd.Series,
    start: date,
    end: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(ticker, start, end, cache_dir)
    prices.to_frame(name="close").to_parquet(path)
