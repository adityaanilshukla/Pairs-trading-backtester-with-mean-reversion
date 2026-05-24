"""HTML tearsheet generator — one self-contained file per run.

Design constraints (Design.md §9.2): no JS dependencies, inline SVG charts,
opens directly in a browser. The footer carries config hash + git SHA for
reproducibility audits (Design.md §9.3).
"""

from __future__ import annotations

import html
from dataclasses import asdict
from io import StringIO
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from pairs.backtest.engine import BacktestResult
from pairs.backtest.portfolio import ClosedTrade
from pairs.reporting.metrics import Metrics
from pairs.reporting.plots import drawdown_figure, equity_curve_figure, zscore_figure


def render_tearsheet(
    result: BacktestResult,
    metrics: Metrics,
    zscore_series: pd.Series,
    output_path: Path,
    *,
    run_id: str | None = None,
    code_sha: str | None = None,
    config_summary: str | None = None,
) -> Path:
    """Write a self-contained HTML tearsheet, return the output path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    equity_svg = _figure_to_svg(equity_curve_figure(result.equity_curve))
    zscore_svg = _figure_to_svg(zscore_figure(zscore_series, result.closed_trades))
    drawdown_svg = _figure_to_svg(drawdown_figure(result.equity_curve))

    metrics_rows = _metrics_table(metrics)
    trades_rows = _trades_table(result.closed_trades)

    footer_bits: list[str] = []
    if run_id:
        footer_bits.append(f"run_id: <code>{html.escape(run_id)}</code>")
    if code_sha:
        footer_bits.append(f"code: <code>{html.escape(code_sha)}</code>")
    if config_summary:
        footer_bits.append(f"config: <code>{html.escape(config_summary)}</code>")
    footer = " &nbsp;|&nbsp; ".join(footer_bits) if footer_bits else ""

    html_doc = _TEMPLATE.format(
        pair_symbol=html.escape(result.pair.symbol),
        equity_svg=equity_svg,
        zscore_svg=zscore_svg,
        drawdown_svg=drawdown_svg,
        metrics_rows=metrics_rows,
        trades_rows=trades_rows,
        footer=footer,
    )
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def _figure_to_svg(fig: Figure) -> str:
    buf = StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    svg = buf.getvalue()
    # Strip the XML declaration and DOCTYPE so it embeds cleanly inside HTML.
    return svg[svg.find("<svg") :]


def _metrics_table(m: Metrics) -> str:
    rows = []
    for k, v in asdict(m).items():
        rows.append(f"<tr><th>{html.escape(k)}</th><td>{_fmt(v)}</td></tr>")
    return "\n".join(rows)


def _trades_table(trades: list[ClosedTrade]) -> str:
    if not trades:
        return "<tr><td colspan='8'><em>No trades.</em></td></tr>"
    out = []
    for t in trades:
        out.append(
            "<tr>"
            f"<td>{html.escape(t.pair.symbol)}</td>"
            f"<td>{html.escape(t.direction.name)}</td>"
            f"<td>{t.entry_time.date()}</td>"
            f"<td>{t.exit_time.date()}</td>"
            f"<td>{t.hold_days}</td>"
            f"<td>{_fmt(t.pnl)}</td>"
            f"<td>{_fmt(t.entry_cost + t.exit_cost + t.borrow_cost)}</td>"
            f"<td>{_fmt(t.net_pnl)}</td>"
            "</tr>"
        )
    return "\n".join(out)


def _fmt(v: object) -> str:
    if isinstance(v, float):
        if v == float("inf"):
            return "∞"
        if v == float("-inf"):
            return "-∞"
        return f"{v:,.4f}"
    return html.escape(str(v))


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Pairs backtest — {pair_symbol}</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1100px; margin: 32px auto; color: #1c1c1c; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  h2 {{ font-size: 16px; margin-top: 32px; border-bottom: 1px solid #ddd; padding-bottom: 4px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ padding: 4px 8px; border-bottom: 1px solid #eee; text-align: left; }}
  th {{ background: #f7f7f7; }}
  td {{ font-variant-numeric: tabular-nums; }}
  .footer {{ margin-top: 40px; font-size: 11px; color: #666; }}
  svg {{ width: 100%; height: auto; }}
</style>
</head>
<body>
<h1>Pairs backtest — {pair_symbol}</h1>

<h2>Equity</h2>
{equity_svg}

<h2>Spread z-score</h2>
{zscore_svg}

<h2>Drawdown</h2>
{drawdown_svg}

<h2>Metrics</h2>
<table>{metrics_rows}</table>

<h2>Trades</h2>
<table>
<thead><tr>
<th>pair</th><th>direction</th><th>entry</th><th>exit</th><th>hold (d)</th>
<th>gross P&amp;L</th><th>costs</th><th>net P&amp;L</th>
</tr></thead>
<tbody>{trades_rows}</tbody>
</table>

<div class="footer">{footer}</div>
</body>
</html>
"""
