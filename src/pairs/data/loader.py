"""Price-data loader with parquet caching.

Returns adjusted-OHLC for each ticker: opens for fills (next-day-open
execution model, Design.md §8.2) and closes for signal generation
and mark-to-market. Other OHLC fields (high, low, volume) are out of scope
until a strategy or risk model needs them.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple, cast

import pandas as pd
import yfinance as yf

from pairs.data.cache import DEFAULT_CACHE_DIR, read_cached, write_cached


class PricePanel(NamedTuple):
    """Wide-format price panel — one column per ticker, indexed by date."""

    opens: pd.DataFrame
    closes: pd.DataFrame

    @property
    def tickers(self) -> list[str]:
        return list(self.closes.columns)


def load_prices(
    tickers: Sequence[str],
    start: date,
    end: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> PricePanel:
    """Load adjusted OHLC for `tickers` over [start, end].

    Returns a PricePanel with `opens` and `closes` DataFrames sharing the
    same date index and ticker columns. Tickers with no resolved data are
    dropped silently.
    """
    if not tickers:
        raise ValueError("tickers must not be empty")
    if end <= start:
        raise ValueError(f"end ({end}) must be after start ({start})")

    cached: dict[str, pd.DataFrame] = {}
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
            if t in fetched:
                df = fetched[t].dropna()
                if df.empty:
                    continue
                cached[t] = df
                write_cached(t, df, start, end, cache_dir)

    if not cached:
        raise RuntimeError(f"No price data resolved for any of {list(tickers)}")

    opens = pd.concat(
        {t: df["open"] for t, df in cached.items()},
        axis=1,
    ).sort_index()
    closes = pd.concat(
        {t: df["close"] for t, df in cached.items()},
        axis=1,
    ).sort_index()
    # Drop rows where any leg is missing — we need a complete cross-section
    # to compute spreads and fills on any given trading day.
    aligned = pd.concat([opens, closes], axis=1, keys=["open", "close"]).dropna()
    return PricePanel(
        opens=cast(pd.DataFrame, aligned.xs("open", axis=1, level=0)),
        closes=cast(pd.DataFrame, aligned.xs("close", axis=1, level=0)),
    )


def _fetch_from_yfinance(
    tickers: Sequence[str],
    start: date,
    end: date,
) -> dict[str, pd.DataFrame]:
    # yfinance treats `end` as exclusive; add a day so user-supplied end is included.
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
        return {}

    result: dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        # MultiIndex: level 0 = ticker, level 1 = field (Open/High/Low/Close/Volume).
        for t in tickers:
            if t not in raw.columns.get_level_values(0):
                continue
            ticker_frame = raw[t]
            if "Open" not in ticker_frame.columns or "Close" not in ticker_frame.columns:
                continue
            result[t] = pd.DataFrame({"open": ticker_frame["Open"], "close": ticker_frame["Close"]})
        return result
    # Single-ticker case — flat columns.
    if "Open" in raw.columns and "Close" in raw.columns:
        result[tickers[0]] = pd.DataFrame({"open": raw["Open"], "close": raw["Close"]})
    return result
