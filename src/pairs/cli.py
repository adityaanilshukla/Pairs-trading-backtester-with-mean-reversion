"""Typer CLI: `pairs <command>`.

M1 ships a single command: `pairs scan --universe <name>`. Later milestones
add `backtest`, `report`, `live run`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from pairs.backtest.engine import run_backtest
from pairs.config import BacktestConfig, ScanConfig
from pairs.core import Pair
from pairs.data.cache import DEFAULT_CACHE_DIR
from pairs.data.loader import load_prices
from pairs.data.universe import resolve_universe
from pairs.reporting.metrics import compute_metrics
from pairs.reporting.tearsheet import render_tearsheet
from pairs.runs import DEFAULT_RESULTS_DIR, compute_run_id, get_code_sha, write_artifacts
from pairs.stats.cointegration import engle_granger, find_cointegrated_pairs, funnel_summary
from pairs.stats.stationarity import half_life as compute_half_life
from pairs.strategy.zscore import ZScoreStrategy

DEFAULT_STRATEGY_CONFIG_DIR = Path("configs/strategies")

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Pairs trading toolkit.")
console = Console()


@app.callback()
def _main() -> None:
    """Root callback — forces subcommand dispatch even when only one is registered."""


@app.command()
def scan(
    universe: str = typer.Option(
        ...,
        "--universe",
        "-u",
        help="Universe name (configs/universes/<name>.yml) or YAML path.",
    ),
    start: str | None = typer.Option(
        None,
        help="Override universe start date (YYYY-MM-DD).",
    ),
    end: str | None = typer.Option(
        None,
        help="Override universe end date (YYYY-MM-DD).",
    ),
    corr_threshold: float = typer.Option(0.7, help="|corr(log_returns)| pre-filter."),
    pvalue_threshold: float = typer.Option(0.05, help="Engle-Granger p-value cutoff."),
    half_life_min: float = typer.Option(2.0, help="Min half-life (days)."),
    half_life_max: float = typer.Option(30.0, help="Max half-life (days)."),
    show_funnel: bool = typer.Option(
        False, "--funnel", help="Print stage-by-stage candidate counts."
    ),
    cache_dir: Path = typer.Option(
        DEFAULT_CACHE_DIR,
        "--cache-dir",
        help="Parquet cache directory for fetched price data.",
    ),
) -> None:
    """Scan a universe for cointegrated pairs and print the survivors."""
    cfg = resolve_universe(universe)
    start_d = date.fromisoformat(start) if start else cfg.date_range.start
    end_d = date.fromisoformat(end) if end else cfg.date_range.end

    console.print(
        f"[bold]Scanning[/bold] universe={cfg.name} "
        f"tickers={len(cfg.tickers)} window=[{start_d}, {end_d}]"
    )

    panel = load_prices(cfg.tickers, start_d, end_d, cache_dir=cache_dir)
    prices = panel.closes
    dropped = len(cfg.tickers) - len(prices.columns)
    if dropped:
        console.print(f"[yellow]Dropped {dropped} ticker(s) with no data.[/yellow]")

    scan_cfg = ScanConfig(
        correlation_threshold=corr_threshold,
        cointegration_pvalue=pvalue_threshold,
        half_life_min_days=half_life_min,
        half_life_max_days=half_life_max,
    )

    if show_funnel:
        counts = funnel_summary(
            prices,
            correlation_threshold=scan_cfg.correlation_threshold,
            pvalue_threshold=scan_cfg.cointegration_pvalue,
            half_life_min_days=scan_cfg.half_life_min_days,
            half_life_max_days=scan_cfg.half_life_max_days,
        )
        console.print(
            f"[dim]funnel:[/dim] {counts['total_candidates']} candidates "
            f"-> {counts['after_correlation']} after corr "
            f"-> {counts['after_cointegration_and_half_life']} after cointegration+half-life"
        )

    pairs = find_cointegrated_pairs(
        prices,
        correlation_threshold=scan_cfg.correlation_threshold,
        pvalue_threshold=scan_cfg.cointegration_pvalue,
        half_life_min_days=scan_cfg.half_life_min_days,
        half_life_max_days=scan_cfg.half_life_max_days,
    )

    if not pairs:
        console.print("[red]No cointegrated pairs survived the funnel.[/red]")
        raise typer.Exit(code=0)

    table = Table(title=f"Cointegrated pairs ({len(pairs)})")
    table.add_column("pair")
    table.add_column("beta", justify="right")
    table.add_column("alpha", justify="right")
    table.add_column("half-life (d)", justify="right")
    for p in sorted(pairs, key=lambda p: p.half_life):
        table.add_row(
            p.symbol,
            f"{p.hedge_ratio:.3f}",
            f"{p.intercept:.3f}",
            f"{p.half_life:.2f}",
        )
    console.print(table)


@app.command()
def backtest(
    pair: str = typer.Option(..., "--pair", help="Pair as TICKER_A/TICKER_B (e.g. 'GS/MS')."),
    formation_start: str = typer.Option(
        ..., "--formation-start", help="Pair fit window start (YYYY-MM-DD)."
    ),
    formation_end: str = typer.Option(
        ..., "--formation-end", help="Pair fit window end — also the first OOS bar."
    ),
    end: str = typer.Option(..., "--end", help="Backtest end (YYYY-MM-DD)."),
    config: str = typer.Option(
        "default",
        "--config",
        help="Strategy config name (configs/strategies/<name>.yml) or YAML path.",
    ),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash"),
    cache_dir: Path = typer.Option(DEFAULT_CACHE_DIR, "--cache-dir"),
    results_dir: Path = typer.Option(DEFAULT_RESULTS_DIR, "--results-dir"),
) -> None:
    """Fit a pair on [formation-start, formation-end] and backtest through `end`."""
    ticker_a, ticker_b = _parse_pair(pair)
    fs = date.fromisoformat(formation_start)
    fe = date.fromisoformat(formation_end)
    bt_end = date.fromisoformat(end)
    if fe <= fs:
        raise typer.BadParameter("formation-end must be after formation-start")
    if bt_end <= fe:
        raise typer.BadParameter("end must be after formation-end")

    cfg_path = _resolve_strategy_config(config)
    bt_config = BacktestConfig.from_yaml(cfg_path)

    console.print(
        f"[bold]Backtest[/bold] pair={ticker_a}/{ticker_b} "
        f"formation=[{fs}, {fe}] OOS=({fe}, {bt_end}] "
        f"config={cfg_path.name}"
    )

    panel = load_prices((ticker_a, ticker_b), fs, bt_end, cache_dir=cache_dir)
    if ticker_a not in panel.tickers or ticker_b not in panel.tickers:
        raise typer.BadParameter(
            f"Missing data for one of the legs; resolved tickers={panel.tickers}"
        )

    formation_closes = panel.closes.loc[: pd.Timestamp(fe), [ticker_a, ticker_b]]
    fitted_pair = _fit_pair(ticker_a, ticker_b, formation_closes, fs, fe)
    console.print(
        f"  fitted β={fitted_pair.hedge_ratio:.3f}, α={fitted_pair.intercept:.3f}, "
        f"half-life={fitted_pair.half_life:.2f}d"
    )

    strategy = ZScoreStrategy(bt_config.strategy)
    result = run_backtest(fitted_pair, panel, strategy, bt_config.costs, initial_cash)

    # Metrics on the OOS slice (after the formation window).
    oos_equity = result.equity_curve.loc[pd.Timestamp(fe) :]
    oos_trades = [t for t in result.closed_trades if t.entry_time.date() > fe]
    metrics = compute_metrics(oos_equity, oos_trades)

    config_dict = _config_dict(bt_config, fitted_pair, fs, fe, bt_end, initial_cash)
    code_sha = get_code_sha()
    run_id = compute_run_id(config_dict, code_sha)
    config_summary = (
        f"window={bt_config.strategy.window}, entry_z={bt_config.strategy.entry_z}, "
        f"exit_z={bt_config.strategy.exit_z}"
    )

    # Render the tearsheet to a tempfile-like path inside results_dir.
    results_dir.mkdir(parents=True, exist_ok=True)
    tearsheet_tmp = results_dir / f".{run_id}.tearsheet.html"
    render_tearsheet(
        result,
        metrics,
        zscore_series=result.daily_snapshots["zscore"],
        output_path=tearsheet_tmp,
        run_id=run_id,
        code_sha=code_sha,
        config_summary=config_summary,
    )
    run_dir = write_artifacts(
        run_id,
        config_dict,
        result,
        metrics,
        tearsheet_html_source=tearsheet_tmp,
        base_dir=results_dir,
    )
    tearsheet_tmp.unlink(missing_ok=True)

    _print_summary(fitted_pair, metrics, run_dir)


# ----- helpers --------------------------------------------------------------


def _parse_pair(pair_str: str) -> tuple[str, str]:
    parts = pair_str.split("/")
    if len(parts) != 2 or not all(parts):
        raise typer.BadParameter(f"--pair must be TICKER_A/TICKER_B, got '{pair_str}'")
    return parts[0].strip().upper(), parts[1].strip().upper()


def _resolve_strategy_config(name_or_path: str) -> Path:
    if name_or_path.endswith((".yml", ".yaml")):
        path = Path(name_or_path)
    else:
        path = DEFAULT_STRATEGY_CONFIG_DIR / f"{name_or_path}.yml"
    if not path.exists():
        raise typer.BadParameter(f"Strategy config not found: {path}")
    return path


def _fit_pair(
    ticker_a: str,
    ticker_b: str,
    closes: pd.DataFrame,
    formation_start: date,
    formation_end: date,
) -> Pair:
    # Try both directions and pick the one with the lower p-value (same
    # convention as the M1 funnel scan).
    forward = engle_granger(closes[ticker_a], closes[ticker_b])
    reverse = engle_granger(closes[ticker_b], closes[ticker_a])
    if forward.pvalue <= reverse.pvalue:
        dep, indep, fit = ticker_a, ticker_b, forward
    else:
        dep, indep, fit = ticker_b, ticker_a, reverse
    # Use the spread half-life from the chosen direction (fresh estimate).
    spread = closes[dep] - fit.beta * closes[indep] - fit.alpha
    hl = compute_half_life(spread)
    return Pair(
        ticker_a=dep,
        ticker_b=indep,
        hedge_ratio=fit.beta,
        intercept=fit.alpha,
        half_life=hl,
        formation_start=formation_start,
        formation_end=formation_end,
    )


def _config_dict(
    cfg: BacktestConfig,
    pair: Pair,
    formation_start: date,
    formation_end: date,
    end: date,
    initial_cash: float,
) -> dict[str, object]:
    return {
        "pair": {
            "ticker_a": pair.ticker_a,
            "ticker_b": pair.ticker_b,
            "hedge_ratio": pair.hedge_ratio,
            "intercept": pair.intercept,
            "half_life": pair.half_life,
        },
        "formation_start": formation_start,
        "formation_end": formation_end,
        "end": end,
        "initial_cash": initial_cash,
        "strategy": cfg.strategy.model_dump(),
        "costs": cfg.costs.model_dump(),
    }


def _print_summary(pair: Pair, metrics: object, run_dir: Path) -> None:
    from pairs.reporting.metrics import Metrics

    assert isinstance(metrics, Metrics)
    t = Table(title=f"Backtest — {pair.symbol}")
    t.add_column("metric")
    t.add_column("value", justify="right")
    for k, v in (
        ("total_return", f"{metrics.total_return:.2%}"),
        ("CAGR", f"{metrics.cagr:.2%}"),
        ("Sharpe", f"{metrics.sharpe:.2f}"),
        ("Sortino", f"{metrics.sortino:.2f}"),
        ("Calmar", f"{metrics.calmar:.2f}"),
        ("max drawdown", f"{metrics.max_drawdown:.2%}"),
        ("DD duration (d)", str(metrics.max_drawdown_duration_days)),
        ("# trades", str(metrics.num_trades)),
        ("win rate", f"{metrics.win_rate:.2%}"),
        ("profit factor", f"{metrics.profit_factor:.2f}"),
        ("avg hold (d)", f"{metrics.avg_hold_days:.1f}"),
    ):
        t.add_row(k, v)
    console.print(t)
    console.print(f"[dim]Artifacts: {run_dir}[/dim]")
    console.print(f"[dim]Tearsheet: {run_dir / 'tearsheet.html'}[/dim]")


if __name__ == "__main__":
    app()
