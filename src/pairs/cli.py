"""Typer CLI: `pairs <command>`.

M1 ships a single command: `pairs scan --universe <name>`. Later milestones
add `backtest`, `report`, `live run`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pairs.config import ScanConfig
from pairs.data.cache import DEFAULT_CACHE_DIR
from pairs.data.loader import load_prices
from pairs.data.universe import resolve_universe
from pairs.stats.cointegration import find_cointegrated_pairs, funnel_summary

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


if __name__ == "__main__":
    app()
