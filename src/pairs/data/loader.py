"""Price-data loader with parquet caching.

Adjusted-close only for M1 — that's all the cointegration test and z-score
strategy consume. Volume/OHLC come in later milestones if needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from pairs.data.cache import DEFAULT_CACHE_DIR, read_cached, write_cached


def load_prices(
    tickers: Sequence[str],
    start: date,
    end: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Load adjusted close prices for `tickers` over [start, end].

    Returns a DataFrame indexed by date with one column per ticker. Missing
    tickers (delisted, bad symbol) are dropped silently with a column-count
    drop the caller can detect.
    """
    if not tickers:
        raise ValueError("tickers must not be empty")
    if end <= start:
        raise ValueError(f"end ({end}) must be after start ({start})")

    cached: dict[str, pd.Series] = {}
    missing: list[str] = []
    for t in tickers:
        hit = read_cached(t, start, end, cache_dir)
        if hit is None:
            missing.append(t)
        else:
            cached[t] = hit

    if missing:
        fetched = _fetch_from_yfinance(missing, start, end)
        for t in missing:
            if t in fetched.columns:
                series = fetched[t].dropna()
                if len(series) == 0:
                    continue
                cached[t] = series
                write_cached(t, series, start, end, cache_dir)

    if not cached:
        raise RuntimeError(f"No price data resolved for any of {list(tickers)}")

    frame = pd.concat(cached.values(), axis=1).sort_index()
    frame.columns = pd.Index(list(cached.keys()))
    return frame


def _fetch_from_yfinance(tickers: Sequence[str], start: date, end: date) -> pd.DataFrame:
    # yfinance treats `end` as exclusive — add a day so the user-supplied end is included.
    raw = yf.download(
        tickers=list(tickers),
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    # yfinance returns either a flat frame (single ticker) or a MultiIndex on columns
    # with level 0 = ticker, level 1 = field. Normalize to one column per ticker.
    if isinstance(raw.columns, pd.MultiIndex):
        closes = {}
        for t in tickers:
            if t in raw.columns.get_level_values(0):
                closes[t] = raw[t]["Close"]
        return pd.DataFrame(closes)
    # Single-ticker case
    return pd.DataFrame({tickers[0]: raw["Close"]})
