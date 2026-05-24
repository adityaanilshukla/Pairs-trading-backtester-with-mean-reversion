# Pairs Trading System — Design Document

**Author:** Aditya
**Status:** Draft v1
**Last updated:** 2026-05-24

---

## 1. Goals & Non-Goals

### Goals
1. **Production-grade statistical arbitrage system** — not a notebook. Modular, tested, reproducible.
2. **Portfolio of cointegrated pairs**, not a single pair. Run continuous screening over a defined universe.
3. **Walk-forward optimization** to avoid in-sample overfitting. All reported metrics are out-of-sample.
4. **Live paper trading harness** — connect to a broker sandbox (Alpaca initially), run the strategy daily, log fills.
5. **Reproducibility** — every backtest result identified by a config hash; rerunning the same config yields identical numbers (modulo broker timing).
6. **Defensible in an interview** — every design choice traceable to a reason, every number to a test.

### Non-Goals
- High-frequency / intraday execution. Daily-close bars only.
- Real money. Paper trading is the ceiling for v1.
- Multi-asset (options, futures, FX). US equities only.
- ML-driven signal generation. Classical statistics (cointegration + z-score) only. ML belongs in a separate v2.
- A web UI. CLI + HTML report output is sufficient.

---

## 2. Success Criteria

The project succeeds if **all** of the following hold:

| Criterion | Target |
|-----------|--------|
| OOS Sharpe on portfolio of pairs (3yr backtest) | ≥ 1.0 after costs |
| Walk-forward stability (variance of OOS Sharpe across folds) | std / mean ≤ 0.5 |
| Test coverage on `src/pairs/` | ≥ 80% |
| End-to-end run time (universe of 100 candidates, full backtest) | ≤ 5 minutes on laptop |
| Paper trading: live-paper Sharpe within 0.3 of backtest Sharpe over 60 days | Yes |
| GitHub presentation: README + tearsheet + reproducible quickstart | Yes |

---

## 3. Repository Layout

```
pairs-trading/
├── pyproject.toml              # uv-managed; pinned versions
├── README.md                   # quickstart, sample tearsheet image, results table
├── ARCHITECTURE.md             # this doc, distilled
├── .github/workflows/
│   ├── ci.yml                  # pytest + ruff + mypy on every push
│   └── nightly-paper.yml       # daily paper-trading run, posts to GitHub Issues
├── configs/
│   ├── universes/
│   │   ├── sp500_financials.yml
│   │   ├── sp500_energy.yml
│   │   └── etf_pairs.yml
│   ├── strategies/
│   │   ├── default.yml         # baseline z-score thresholds
│   │   └── aggressive.yml
│   └── backtests/
│       └── 2020_2024.yml       # date ranges, capital, costs
├── src/pairs/
│   ├── __init__.py
│   ├── data/
│   │   ├── loader.py           # yfinance + local parquet cache
│   │   ├── universe.py         # ticker list resolution from configs
│   │   └── cache.py            # disk cache w/ hash-based invalidation
│   ├── stats/
│   │   ├── cointegration.py    # ADF, Engle-Granger, Johansen
│   │   ├── hedge_ratio.py      # rolling OLS, Kalman filter variant
│   │   └── stationarity.py     # half-life of mean reversion
│   ├── strategy/
│   │   ├── base.py             # Strategy ABC
│   │   ├── zscore.py           # standard z-score entry/exit
│   │   └── ou.py               # Ornstein-Uhlenbeck variant (v1.1)
│   ├── backtest/
│   │   ├── engine.py           # event-driven backtester
│   │   ├── portfolio.py        # multi-pair allocation, position sizing
│   │   ├── execution.py        # fill simulation, slippage models
│   │   └── costs.py            # commission, borrow, spread models
│   ├── optimization/
│   │   ├── walk_forward.py     # rolling train/test splits
│   │   ├── grid.py             # parameter grid search
│   │   └── selection.py        # pair-ranking + portfolio construction
│   ├── reporting/
│   │   ├── metrics.py          # Sharpe, Sortino, Calmar, drawdown
│   │   ├── tearsheet.py        # HTML report generation
│   │   └── plots.py            # matplotlib visualizations
│   ├── live/
│   │   ├── broker.py           # broker abstraction
│   │   ├── alpaca_adapter.py   # Alpaca paper-trading impl
│   │   ├── runner.py           # daily orchestrator
│   │   └── state.py            # SQLite-backed position state
│   ├── cli.py                  # typer-based CLI entrypoint
│   └── config.py               # pydantic settings models
├── tests/
│   ├── unit/                   # mirrors src/ structure
│   ├── integration/            # end-to-end with fixtures
│   ├── fixtures/
│   │   ├── synthetic_pairs.py  # known-cointegrated synthetic data
│   │   └── snapshots/          # frozen yfinance pulls
│   └── conftest.py
├── notebooks/                  # exploration only, not on critical path
│   ├── 01_cointegration_exploration.ipynb
│   └── 02_walk_forward_visualization.ipynb
├── scripts/
│   ├── run_backtest.sh
│   ├── update_data_cache.sh
│   └── deploy_paper.sh
└── data/                       # gitignored
    ├── cache/                  # parquet files from yfinance
    └── results/                # backtest outputs, hashed by config
```

**Layout reasoning:**
- `src/` layout (not flat) so `import pairs` resolves only the installed package, never the working directory. Catches import errors that flat layouts hide.
- Submodules are **vertical slices by concern**, not by data flow. `stats/` does math, `strategy/` makes decisions, `backtest/` simulates. Each module independently testable.
- `configs/` separate from code — every backtest is "code + config", and configs are commit-pinned.
- `live/` isolated from `backtest/` — but both consume the same `strategy/` module. Same logic in research and production.

---

## 4. Core Abstractions

The system has four core types. Everything else is plumbing.

### 4.1 `Pair`
```python
@dataclass(frozen=True)
class Pair:
    ticker_a: str
    ticker_b: str
    hedge_ratio: float        # β at time of construction
    intercept: float          # α at time of construction
    half_life: float          # mean-reversion half-life in days
    formation_period: tuple[date, date]  # the data window β was fit on
```
Immutable. A pair fitted on Jan-Jun 2023 data is a different `Pair` from one fitted on Mar-Aug 2023 data. The whole point of walk-forward is refitting these.

### 4.2 `Signal`
```python
@dataclass(frozen=True)
class Signal:
    timestamp: datetime
    pair: Pair
    zscore: float
    action: Literal['enter_long', 'enter_short', 'exit', 'hold']
    confidence: float         # for portfolio-level position sizing
```
Pure function of price history + pair definition + strategy params. No state, no side effects.

### 4.3 `Position`
```python
@dataclass
class Position:
    pair: Pair
    direction: Literal[-1, 0, 1]      # short, flat, long the spread
    entry_time: datetime
    entry_prices: tuple[float, float] # (price_a, price_b) at entry
    notional: float                   # $ size of each leg
    units_a: float                    # shares of A
    units_b: float                    # shares of B (negative if short)
```
Mutable state. Lives in the portfolio. Updated by fills.

### 4.4 `Strategy` (ABC)
```python
class Strategy(ABC):
    @abstractmethod
    def generate_signal(self, pair: Pair, prices: pd.DataFrame) -> Signal: ...

    @abstractmethod
    def size_position(self, signal: Signal, portfolio_state: dict) -> float: ...
```
The strategy is stateless. All state lives in the portfolio. This means the same `Strategy` instance is used in both backtest and live trading — no code drift.

---

## 5. Data Flow

### 5.1 Backtest pipeline
```
Universe config → Data loader (cached) → Pair candidates
    → Cointegration filter (Engle-Granger, p < 0.05)
    → Pair construction (rolling OLS β, half-life estimate)
    → Walk-forward splits (train/test windows)
    → For each fold:
        → Refit β on training window
        → Generate signals on test window
        → Backtest engine (event-driven, daily bars)
        → Per-fold metrics
    → Aggregate OOS metrics
    → Tearsheet HTML report
```

### 5.2 Live pipeline (daily, 16:30 ET)
```
Load active pairs (from SQLite state)
    → Pull latest close prices (cached)
    → Compute current z-scores
    → Generate signals (same code path as backtest)
    → Reconcile against current positions
    → Submit orders to Alpaca paper API
    → Log fills, update state, write daily journal entry
    → On Sunday: refit pairs (walk-forward step forward by 1 week)
```

**Critical invariant:** the signal generation function is identical in both pipelines. If `strategy.generate_signal()` produces signal X for prices P in backtest, it produces signal X for prices P in live. This is the only way to trust that backtest performance translates.

---

## 6. Walk-Forward Optimization

Avoiding overfitting is the entire game. The framework:

```
Total window: 2018-01-01 to 2024-12-31  (7 years)
Training window: 2 years (504 trading days)
Test window: 6 months (126 trading days)
Step: 6 months (rolling, non-overlapping test sets)

Folds:
  Fold 1: train [2018-01, 2020-01) → test [2020-01, 2020-07)
  Fold 2: train [2018-07, 2020-07) → test [2020-07, 2021-01)
  ...
  Fold 12: train [2022-07, 2024-07) → test [2024-07, 2025-01)
```

For each fold:
1. Identify cointegrated pairs on training data (Engle-Granger p < 0.05)
2. Fit hedge ratio on training data (rolling OLS, last 60d)
3. Estimate strategy params on training data (z-score window, entry/exit thresholds via grid search)
4. Apply the **frozen** strategy to test data
5. Record OOS metrics

**Reported numbers are concatenations of OOS test windows.** Nothing is ever evaluated on its training data.

**Robustness check:** parameter heatmap across folds. If the optimal entry-z is 1.5 in fold 1, 2.0 in fold 2, and 0.75 in fold 3, the strategy isn't stable — and that's exactly the kind of red flag that walk-forward exposes.

---

## 7. Universe & Pair Selection

### 7.1 Universe definition
Per `configs/universes/*.yml`:
```yaml
name: sp500_financials
constituents:
  source: github  # https://github.com/datasets/s-and-p-500-companies
  filter:
    gics_sector: Financials
    market_cap_min: 5_000_000_000
date_range:
  start: 2018-01-01
  end: 2024-12-31
```

### 7.2 Pair generation
From a universe of N tickers, candidate pairs = C(N, 2).
- S&P financials: ~70 stocks → 2,415 candidate pairs.
- Filter aggressively before expensive cointegration test:
  1. **Correlation pre-filter**: keep pairs with |corr(log_returns)| > 0.7. Cuts ~95%.
  2. **Engle-Granger test**: keep pairs with p < 0.05 on training window.
  3. **Half-life filter**: keep pairs with mean-reversion half-life between 2 and 30 days. <2d is noise, >30d ties up capital.
  4. **Liquidity filter**: average dollar volume > $10M/day on both legs.

Expected funnel: 2,415 → ~120 (corr) → ~30 (cointegration) → ~20 (half-life) → ~15 tradeable pairs.

### 7.3 Portfolio construction
From the ~15 surviving pairs:
- Allocate equal risk (not equal notional) per pair, scaled by spread volatility.
- Cap individual pair allocation at 15% of capital.
- Maximum 10 concurrent open positions across all pairs.
- Position sizing: 2% volatility target per pair (ann.), Kelly-fraction capped at 0.25.

---

## 8. Backtest Engine

**Event-driven, not vectorized.** Vectorized backtests are 10x faster but make it nearly impossible to add realistic execution logic (queueing, partial fills, intraday stops). For daily bars, the speed difference is irrelevant.

### 8.1 Event loop
```python
for ts in trading_days:
    # 1. Mark-to-market existing positions
    portfolio.update_marks(prices_at(ts))

    # 2. Generate signals for all active pairs
    signals = [strategy.generate_signal(p, prices_to(ts)) for p in pairs]

    # 3. Reconcile signals against current positions
    orders = portfolio.reconcile(signals)

    # 4. Simulate fills (next-day-open, slippage, costs)
    fills = execution.fill(orders, prices_next(ts))

    # 5. Update portfolio state
    portfolio.apply_fills(fills)

    # 6. Record snapshot
    journal.record(ts, portfolio.snapshot())
```

### 8.2 Execution assumptions
- **Fills at next day's open**, not same-day close (avoid look-ahead bias).
- **Slippage**: 5bps per leg on entry/exit. Configurable.
- **Commissions**: $0 (Alpaca-realistic), but kept as a parameter.
- **Borrow cost on shorts**: 30bps annualized, deducted daily on the short leg.
- **No partial fills**, no rejected orders. Daily-close strategy doesn't need them.

### 8.3 Cost model
```python
def round_trip_cost(notional: float, side: int) -> float:
    commission = 0
    slippage   = notional * 5e-4
    borrow     = notional * 30e-4 / 252 * hold_days if side == -1 else 0
    return commission + slippage + borrow
```

---

## 9. Reporting

### 9.1 Metrics
Computed per-fold and aggregated:
- Total return, CAGR
- Sharpe (rf=4%), Sortino, Calmar
- Max drawdown, drawdown duration
- Win rate, profit factor, avg hold period
- Per-pair contribution to returns
- Pair-level Sharpe distribution

### 9.2 HTML tearsheet
Self-contained HTML file, opens in browser, includes:
- Equity curve (strategy vs SPY benchmark)
- Per-fold OOS Sharpe bar chart
- Z-score panels for top 3 pairs by P&L
- Parameter heatmaps across folds
- Trade-by-trade table (sortable)
- Configuration hash + git SHA at the bottom

Generated by `pairs report <run_id>`. No JS dependencies — pure HTML + inline SVG charts (matplotlib `savefig` to SVG, embedded).

### 9.3 Reproducibility
Every backtest run gets a unique ID = `hash(config + code_sha + universe_resolution_date)`. Stored under `data/results/<run_id>/`:
- `config.yml` (frozen copy)
- `metrics.json`
- `trades.parquet`
- `equity.parquet`
- `tearsheet.html`

Rerunning with the same config produces the same `run_id` (and ideally identical files; if not, that's a bug).

---

## 10. Live Paper Trading

### 10.1 Architecture
```
cron @ 16:35 ET, weekdays
  ↓
pairs live run --config configs/live/production.yml
  ↓
LiveRunner
  ↓ load pairs from state, fetch closes, generate signals
  ↓
AlpacaBroker (sandbox)
  ↓
Fills logged to SQLite
  ↓
Daily journal entry appended (markdown, in repo)
```

### 10.2 State management
SQLite at `data/state.db`:
- `pairs` table: active pairs + their fitted parameters + next-refit-date
- `positions` table: current open positions
- `orders` table: every order submitted + fill status
- `journal` table: daily P&L, signal counts, errors

### 10.3 Safety
- **Kill switch**: any unhandled exception or broker error → no orders submitted, alert via GitHub Issues API.
- **Sanity checks before order submission**:
  - Notional per order < 20% of paper capital
  - No more than 3 entries per day across the portfolio
  - Spread z-score within sane bounds (|z| < 5)
- **Reconciliation**: every morning, fetch broker positions and compare to local state. Halt on mismatch.

---

## 11. Testing Strategy

### 11.1 Unit tests
Each module independently tested with deterministic inputs:
- `stats/cointegration.py`: feed synthetic cointegrated pairs (generated from known OU process), verify p-values are low. Feed independent random walks, verify p-values are high.
- `stats/hedge_ratio.py`: feed known linear relationships, verify recovered β matches.
- `strategy/zscore.py`: feed canned z-score paths, verify entry/exit signals fire at correct timestamps.
- `backtest/engine.py`: feed a 2-day toy dataset with a known position change, verify P&L matches hand calculation.

### 11.2 Integration tests
- Full pipeline on a fixed snapshot of yfinance data (committed as parquet fixtures).
- Assertion: running the default config produces a specific equity curve hash.

### 11.3 Property tests (hypothesis)
- For any strategy with `entry_z > exit_z`, a position once opened must eventually close (modulo end-of-data).
- For any fold, OOS Sharpe must be computed only from the test window.
- For any backtest, total P&L = sum of per-trade P&L + sum of per-day MTM = portfolio.final_equity - portfolio.initial_equity.

### 11.4 Coverage target
- `src/pairs/stats/`: 95%+
- `src/pairs/strategy/`: 95%+
- `src/pairs/backtest/`: 90%+
- `src/pairs/live/`: 70%+ (broker integration paths are mocked)

---

## 12. Tech Stack

| Concern | Tool | Why |
|---------|------|-----|
| Package mgmt | `uv` | Fast, modern, lockfile-driven |
| Config | `pydantic` v2 + YAML | Type-safe configs with validation |
| CLI | `typer` | Auto-generated help, type-checked args |
| Data | `pandas` + `polars` (where hot) | Standard; polars for vectorized cointegration sweep |
| Stats | `statsmodels` | ADF, OLS, RollingOLS, Engle-Granger |
| Plotting | `matplotlib` + `plotly` for tearsheet | Mpl for static, plotly for interactive HTML |
| Storage | `parquet` (results), `SQLite` (live state) | Parquet for columnar analytics; SQLite for transactional state |
| Broker | `alpaca-py` (sandbox) | Best free paper API, REST-based |
| Testing | `pytest`, `hypothesis`, `pytest-cov` | Standard |
| Lint/format | `ruff` | Replaces black + isort + flake8 |
| Types | `mypy` strict mode | Catch errors at design time |
| CI | GitHub Actions | Free for public repos |

---

## 13. Build Order (Milestones)

### M1 — Foundation (week 1)
- Repo scaffold, `uv` setup, CI, pre-commit hooks
- `data/loader.py` with yfinance + parquet cache
- `stats/cointegration.py` with full test suite
- `stats/hedge_ratio.py` (rolling OLS) with tests
- **Deliverable:** `pairs scan --universe sp500_financials` prints a table of cointegrated pairs

### M2 — Backtester (week 2)
- `strategy/zscore.py`
- `backtest/engine.py` (single pair)
- `reporting/metrics.py` + basic tearsheet
- **Deliverable:** `pairs backtest --pair GS/MS --config default` produces HTML tearsheet

### M3 — Portfolio (week 3)
- `backtest/portfolio.py` (multi-pair)
- `optimization/selection.py` (pair ranking)
- Risk-parity sizing
- **Deliverable:** Portfolio backtest of 10+ pairs

### M4 — Walk-forward (week 4)
- `optimization/walk_forward.py`
- `optimization/grid.py`
- Per-fold tearsheet with stability metrics
- **Deliverable:** Full walk-forward analysis, README results table

### M5 — Live paper (week 5–6)
- `live/broker.py`, `live/alpaca_adapter.py`
- `live/runner.py`, `live/state.py`
- Cron + GitHub Actions nightly run
- Kill-switch + reconciliation
- **Deliverable:** Live paper trading for 30+ days with daily journals committed

### M6 — Polish (week 7)
- README with sample tearsheet image
- Architecture diagram
- Performance optimization (universe scan in <5min)
- Demo notebook for interview presentation

**Total: ~7 weeks of evenings/weekends.** Realistic given LeetCode commitments running in parallel.

---

## 14. Risks & Open Questions

### Risks
1. **Survivorship bias in universe**: yfinance gives current-S&P constituents, not point-in-time. Mitigation: accept this, note it in README, optionally use Norgate/CRSP later.
2. **Data quality on splits/dividends**: yfinance adjustments are sometimes wrong. Mitigation: spot-check known splits, consider tiingo as backup.
3. **Regime shifts**: cointegration relationships break (2020 covid, 2022 rate shock). Walk-forward catches this in metrics but doesn't prevent it. Mitigation: continuous monitoring in live, automatic pair-rejection if recent z-score exceeds 4σ.
4. **Scope creep**: full plan is 7 weeks. Realistic risk it stretches to 12+. Mitigation: M1–M3 are the actual portfolio piece; M5–M6 are bonus.

### Open questions
- **Should the strategy be net market-neutral?** Currently each pair is dollar-neutral but the portfolio is not necessarily β-neutral. Decision: keep dollar-neutral per pair, accept residual market exposure for v1.
- **Hedge ratio: rolling OLS or Kalman filter?** Rolling OLS is simpler and well-understood. Kalman is more elegant but harder to debug. Decision: rolling OLS for v1, Kalman as v1.1 experiment.
- **Universe expansion**: ETF pairs (XLF/XLK), commodity ETFs (GLD/SLV), international ADRs? Decision: post-M6 expansion.

---

## 15. What This Demonstrates (Interview Angle)

When asked "walk me through this project":

1. **Statistical rigor**: cointegration testing, walk-forward validation, OOS metrics only
2. **Software engineering**: package structure, type safety, test coverage, CI
3. **Systems thinking**: shared signal logic between research and production, reproducibility via config hashing
4. **Risk awareness**: explicit cost model, survivorship bias acknowledged, kill switches in live
5. **Quant fundamentals**: hedge ratios, z-scores, half-life, risk parity, Sharpe vs Sortino tradeoffs

The interesting answer to "why does this strategy work?" is: it doesn't always. Walk-forward proves it works in some regimes and breaks in others. That's the honest answer — and being able to give it credibly is what separates someone who's run real backtests from someone who's read about them.
