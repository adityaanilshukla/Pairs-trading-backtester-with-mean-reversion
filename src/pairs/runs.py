"""Run identity and artifact persistence.

Per the reproducibility invariant (Design.md §9.3): run_id = stable hash of (config + code SHA).
Two runs with identical inputs yield identical IDs and (ideally) identical
artifacts. Changing strategy params, costs, or pair construction must
change the hash; if it doesn't, that's a bug to fix.

M2 simplification: we hash config + code only. Once data lineage is
tracked (M4+), the data resolution date will be folded in too.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pairs.backtest.engine import BacktestResult
from pairs.reporting.metrics import Metrics

DEFAULT_RESULTS_DIR = Path("data/results")


def get_code_sha() -> str:
    """Short git SHA of HEAD, or 'unknown' outside a git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def compute_run_id(config: dict[str, Any], code_sha: str) -> str:
    """Stable 12-char hash of `config` + `code_sha`.

    The config is canonicalised with sorted keys and string-safe defaults so
    equivalent dicts (just reordered) hash identically.
    """
    canonical = json.dumps(config, sort_keys=True, default=_json_default)
    h = hashlib.sha256(f"{canonical}|{code_sha}".encode()).hexdigest()
    return h[:12]


def write_artifacts(
    run_id: str,
    config: dict[str, Any],
    result: BacktestResult,
    metrics: Metrics,
    tearsheet_html_source: Path | None = None,
    base_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Persist a backtest run under `base_dir/<run_id>/` and return that path."""
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.yml").write_text(yaml.safe_dump(config, sort_keys=True))
    (run_dir / "metrics.json").write_text(
        json.dumps(asdict(metrics), indent=2, default=_json_default)
    )

    result.equity_curve.to_frame("equity").to_parquet(run_dir / "equity.parquet")
    _trades_frame(result).to_parquet(run_dir / "trades.parquet")

    if tearsheet_html_source is not None and tearsheet_html_source.exists():
        # Always materialise the tearsheet inside the run dir for self-contained sharing.
        (run_dir / "tearsheet.html").write_text(
            tearsheet_html_source.read_text(encoding="utf-8"), encoding="utf-8"
        )

    return run_dir


# ----- helpers ------------------------------------------------------------


def _json_default(o: Any) -> Any:
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if isinstance(o, datetime | date):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serialisable")


def _trades_frame(result: BacktestResult) -> pd.DataFrame:
    if not result.closed_trades:
        return pd.DataFrame(
            columns=[
                "pair",
                "direction",
                "entry_time",
                "exit_time",
                "hold_days",
                "pnl",
                "entry_cost",
                "exit_cost",
                "borrow_cost",
                "net_pnl",
            ]
        )
    rows = []
    for t in result.closed_trades:
        rows.append(
            {
                "pair": t.pair.symbol,
                "direction": t.direction.name,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "hold_days": t.hold_days,
                "pnl": t.pnl,
                "entry_cost": t.entry_cost,
                "exit_cost": t.exit_cost,
                "borrow_cost": t.borrow_cost,
                "net_pnl": t.net_pnl,
            }
        )
    return pd.DataFrame(rows)
