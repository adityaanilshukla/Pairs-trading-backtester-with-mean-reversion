# Pairs Trading System

Statistical arbitrage on cointegrated US equity pairs, with walk-forward validation and a paper-trading harness. Daily bars only; classical statistics (cointegration + z-score) — no ML.

See `Design.md` for the full design document.

## Quickstart

```bash
uv sync
uv run pairs scan --universe sp500_financials
```

## Status

Pre-implementation. Currently building **M1 — Foundation** (data loader, cointegration test, hedge-ratio estimator, `pairs scan` CLI). See `Design.md` §13 for the milestone plan.
