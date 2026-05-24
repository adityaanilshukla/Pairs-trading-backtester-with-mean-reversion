from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pairs.backtest.engine import BacktestResult
from pairs.backtest.portfolio import ClosedTrade
from pairs.core import Direction, Pair
from pairs.reporting.metrics import Metrics, compute_metrics
from pairs.reporting.tearsheet import render_tearsheet


def _pair() -> Pair:
    return Pair(
        ticker_a="A",
        ticker_b="B",
        hedge_ratio=1.0,
        intercept=0.0,
        half_life=10.0,
        formation_start=date(2022, 1, 1),
        formation_end=date(2023, 1, 1),
    )


def _trade(pair: Pair, pnl: float = 50.0) -> ClosedTrade:
    return ClosedTrade(
        pair=pair,
        direction=Direction.LONG,
        entry_time=datetime(2023, 6, 1),
        exit_time=datetime(2023, 6, 5),
        entry_prices=(100.0, 100.0),
        exit_prices=(101.0, 100.0),
        units_a=100.0,
        units_b=-100.0,
        pnl=pnl,
        entry_cost=2.0,
        exit_cost=2.0,
        borrow_cost=1.0,
    )


def test_render_tearsheet_writes_self_contained_html(tmp_path: Path) -> None:
    idx = pd.date_range("2023-01-02", periods=50, freq="B")
    equity = pd.Series(100_000 + np.linspace(0, 5_000, 50), index=idx, name="equity")
    zscore = pd.Series(np.sin(np.arange(50) / 5), index=idx, name="z")
    pair = _pair()
    result = BacktestResult(
        pair=pair,
        equity_curve=equity,
        daily_snapshots=pd.DataFrame(),
        closed_trades=[_trade(pair)],
        initial_cash=100_000.0,
    )
    metrics = compute_metrics(equity, result.closed_trades, risk_free_rate=0.0)
    out = tmp_path / "tearsheet.html"

    written = render_tearsheet(
        result,
        metrics,
        zscore_series=zscore,
        output_path=out,
        run_id="abc123",
        code_sha="deadbeef",
        config_summary="ZScore(window=60)",
    )

    assert written == out
    body = out.read_text(encoding="utf-8")
    # Pair symbol, run_id, and at least one inline SVG should all be present.
    assert "A/B" in body
    assert "abc123" in body
    assert "<svg" in body
    # No external dependencies (no <script>, no <link>).
    assert "<script" not in body
    assert "<link" not in body


def test_render_tearsheet_handles_no_trades(tmp_path: Path) -> None:
    idx = pd.date_range("2023-01-02", periods=20, freq="B")
    equity = pd.Series(100_000.0, index=idx, name="equity")
    zscore = pd.Series(0.0, index=idx, name="z")
    result = BacktestResult(
        pair=_pair(),
        equity_curve=equity,
        daily_snapshots=pd.DataFrame(),
        closed_trades=[],
        initial_cash=100_000.0,
    )
    metrics: Metrics = compute_metrics(equity, [], risk_free_rate=0.0)
    out = tmp_path / "empty.html"
    render_tearsheet(result, metrics, zscore_series=zscore, output_path=out)
    body = out.read_text(encoding="utf-8")
    assert "No trades" in body
