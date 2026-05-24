import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pairs.backtest.engine import BacktestResult
from pairs.backtest.portfolio import ClosedTrade
from pairs.core import Direction, Pair
from pairs.reporting.metrics import compute_metrics
from pairs.runs import compute_run_id, get_code_sha, write_artifacts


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


def test_run_id_is_stable_for_same_inputs() -> None:
    cfg = {"a": 1, "b": [1, 2, 3], "nested": {"x": 0.5}}
    assert compute_run_id(cfg, "abc123") == compute_run_id(cfg, "abc123")


def test_run_id_is_stable_against_key_reordering() -> None:
    cfg_a = {"a": 1, "b": 2}
    cfg_b = {"b": 2, "a": 1}
    assert compute_run_id(cfg_a, "sha") == compute_run_id(cfg_b, "sha")


def test_run_id_changes_when_config_changes() -> None:
    base = {"window": 60}
    changed = {"window": 30}
    assert compute_run_id(base, "sha") != compute_run_id(changed, "sha")


def test_run_id_changes_when_code_sha_changes() -> None:
    cfg = {"k": "v"}
    assert compute_run_id(cfg, "aaa") != compute_run_id(cfg, "bbb")


def test_run_id_is_twelve_chars_hex() -> None:
    run_id = compute_run_id({"k": "v"}, "sha")
    assert len(run_id) == 12
    int(run_id, 16)  # must be hex


def test_get_code_sha_returns_string() -> None:
    sha = get_code_sha()
    assert isinstance(sha, str)
    assert sha  # non-empty (either real SHA or "unknown")


def _make_result(pair: Pair, with_trade: bool = True) -> BacktestResult:
    idx = pd.date_range("2023-01-02", periods=20, freq="B")
    equity = pd.Series(100_000 + np.linspace(0, 1_000, 20), index=idx, name="equity")
    trades = []
    if with_trade:
        trades.append(
            ClosedTrade(
                pair=pair,
                direction=Direction.LONG,
                entry_time=datetime(2023, 1, 3),
                exit_time=datetime(2023, 1, 10),
                entry_prices=(100.0, 100.0),
                exit_prices=(101.0, 100.0),
                units_a=100.0,
                units_b=-100.0,
                pnl=100.0,
                entry_cost=2.0,
                exit_cost=2.0,
                borrow_cost=1.0,
            )
        )
    return BacktestResult(
        pair=pair,
        equity_curve=equity,
        daily_snapshots=pd.DataFrame(),
        closed_trades=trades,
        initial_cash=100_000.0,
    )


def test_write_artifacts_creates_expected_files(tmp_path: Path) -> None:
    result = _make_result(_pair())
    metrics = compute_metrics(result.equity_curve, result.closed_trades, risk_free_rate=0.0)
    config = {"strategy": {"window": 60, "entry_z": 2.0}}

    run_dir = write_artifacts("rid_test", config, result, metrics, base_dir=tmp_path)

    assert (run_dir / "config.yml").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "equity.parquet").exists()
    assert (run_dir / "trades.parquet").exists()

    loaded_cfg = yaml.safe_load((run_dir / "config.yml").read_text())
    assert loaded_cfg == config

    loaded_metrics = json.loads((run_dir / "metrics.json").read_text())
    assert "sharpe" in loaded_metrics

    trades_df = pd.read_parquet(run_dir / "trades.parquet")
    assert "net_pnl" in trades_df.columns
    assert len(trades_df) == 1


def test_write_artifacts_handles_no_trades(tmp_path: Path) -> None:
    result = _make_result(_pair(), with_trade=False)
    metrics = compute_metrics(result.equity_curve, [], risk_free_rate=0.0)
    run_dir = write_artifacts("empty", {}, result, metrics, base_dir=tmp_path)
    trades_df = pd.read_parquet(run_dir / "trades.parquet")
    assert trades_df.empty


def test_write_artifacts_copies_tearsheet_if_provided(tmp_path: Path) -> None:
    result = _make_result(_pair())
    metrics = compute_metrics(result.equity_curve, result.closed_trades, risk_free_rate=0.0)
    src = tmp_path / "src.html"
    src.write_text("<html>hi</html>", encoding="utf-8")
    run_dir = write_artifacts(
        "rid", {}, result, metrics, tearsheet_html_source=src, base_dir=tmp_path
    )
    copied = run_dir / "tearsheet.html"
    assert copied.exists()
    assert copied.read_text(encoding="utf-8") == "<html>hi</html>"


def test_compute_run_id_handles_dates_in_config() -> None:
    # Should not raise even when values aren't natively JSON-serializable.
    cfg = {"window": [date(2022, 1, 1), date(2023, 1, 1)]}
    rid = compute_run_id(cfg, "sha")
    assert len(rid) == 12


def test_compute_run_id_rejects_unsupported_types() -> None:
    class Weird:
        pass

    with pytest.raises(TypeError):
        compute_run_id({"x": Weird()}, "sha")
