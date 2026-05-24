"""End-to-end CLI smoke test for `pairs scan`.

Pre-seeds the parquet cache with a synthetic cointegrated pair so the loader
never hits the network. Exercises: universe YAML resolution, the
cache-hit path of the loader, the full filter funnel, and rich table output.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from pairs.cli import app
from pairs.data.cache import write_cached
from tests.fixtures.synthetic_pairs import (
    make_cointegrated_pair,
    make_independent_random_walks,
)


def _to_ohlc(series: pd.Series) -> pd.DataFrame:
    """Synthetic OHLC: treat the close series as both the open and the close.

    Good enough for funnel tests that don't care about intra-bar timing.
    Backtest engine tests construct OHLC with distinct opens explicitly.
    """
    return pd.DataFrame({"open": series.to_numpy(), "close": series.to_numpy()}, index=series.index)


def test_scan_prints_survivors_against_seeded_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    universes_dir = tmp_path / "universes"
    universes_dir.mkdir()

    # Synthetic universe of 3 tickers: a cointegrated pair (Y, X) and a
    # noise ticker (Z) that shouldn't survive the funnel.
    pair = make_cointegrated_pair(n=750, beta=2.0, kappa=0.15, seed=7)
    _, noise = make_independent_random_walks(n=750, seed=11)

    # Align indices and dates.
    start_d, end_d = pair.x.index[0].date(), pair.x.index[-1].date()
    write_cached("X", _to_ohlc(pair.x), start_d, end_d, cache_dir=cache_dir)
    write_cached("Y", _to_ohlc(pair.y), start_d, end_d, cache_dir=cache_dir)
    write_cached("Z", _to_ohlc(noise.reindex(pair.x.index)), start_d, end_d, cache_dir=cache_dir)

    universe_path = universes_dir / "synthetic.yml"
    universe_path.write_text(
        f"name: synthetic\n"
        f"tickers: [X, Y, Z]\n"
        f"date_range:\n"
        f"  start: {start_d.isoformat()}\n"
        f"  end: {end_d.isoformat()}\n"
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "scan",
            "--universe",
            str(universe_path),
            "--cache-dir",
            str(cache_dir),
            "--funnel",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Cointegrated pairs" in result.output
    # The cointegrated pair must appear regardless of which direction won.
    assert "Y/X" in result.output or "X/Y" in result.output
    # The noise ticker shouldn't form a survivor with either leg.
    survivor_lines = [ln for ln in result.output.splitlines() if "/" in ln and "│" in ln]
    assert all("Z" not in ln for ln in survivor_lines)


def test_scan_handles_no_survivors(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    universes_dir = tmp_path / "universes"
    universes_dir.mkdir()

    a, b = make_independent_random_walks(n=500, seed=3)
    start_d, end_d = a.index[0].date(), a.index[-1].date()
    write_cached("A", _to_ohlc(a), start_d, end_d, cache_dir=cache_dir)
    write_cached("B", _to_ohlc(b), start_d, end_d, cache_dir=cache_dir)

    universe_path = universes_dir / "noise.yml"
    universe_path.write_text(
        f"name: noise\n"
        f"tickers: [A, B]\n"
        f"date_range:\n"
        f"  start: {start_d.isoformat()}\n"
        f"  end: {end_d.isoformat()}\n"
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["scan", "--universe", str(universe_path), "--cache-dir", str(cache_dir)],
    )

    # Exit code 0 even when nothing survives — that's a clean negative result,
    # not an error.
    assert result.exit_code == 0, result.output
    assert "No cointegrated pairs" in result.output


def test_scan_overrides_start_end_dates(tmp_path: Path) -> None:
    """The --start/--end flags should override the universe's date_range."""
    cache_dir = tmp_path / "cache"
    universes_dir = tmp_path / "universes"
    universes_dir.mkdir()

    pair = make_cointegrated_pair(n=600, kappa=0.15, seed=5)
    start_d, end_d = pair.x.index[0].date(), pair.x.index[-1].date()
    # Seed cache for a window that the CLI will request via --start/--end:
    cli_start, cli_end = date(2020, 1, 6), pair.x.index[400].date()
    sub_x = pair.x.loc[: pd.Timestamp(cli_end)]
    sub_y = pair.y.loc[: pd.Timestamp(cli_end)]
    write_cached("X", _to_ohlc(sub_x), cli_start, cli_end, cache_dir=cache_dir)
    write_cached("Y", _to_ohlc(sub_y), cli_start, cli_end, cache_dir=cache_dir)

    universe_path = universes_dir / "dated.yml"
    universe_path.write_text(
        f"name: dated\n"
        f"tickers: [X, Y]\n"
        f"date_range:\n"
        f"  start: {start_d.isoformat()}\n"
        f"  end: {end_d.isoformat()}\n"
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "scan",
            "--universe",
            str(universe_path),
            "--start",
            cli_start.isoformat(),
            "--end",
            cli_end.isoformat(),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"window=[{cli_start}, {cli_end}]" in result.output
