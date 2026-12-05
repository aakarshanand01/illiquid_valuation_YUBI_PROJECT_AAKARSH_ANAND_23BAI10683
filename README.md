# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

Price non-actively-traded fixed-income instruments with a point clean-price estimate, a finite-sample distribution-free calibrated price interval $[P_{\text{lo}}, P_{\text{hi}}]$, an out-of-distribution (`LOW_CONFIDENCE`) abstain flag, and an automated empirical coverage proof.

## Architecture

```mermaid
flowchart LR
    M["Market Data<br/>(Simulator / Real CSV)"] --> C["NSS Curve Fit<br/>r(t) via Variable Projection"]
    M --> YTM["Brent YTM Solver<br/>s = y - r(T) in bps"]
    C --> YTM
    YTM --> FEAT["Causal Feature Store<br/>(trade_date &lt; as_of)"]
    FEAT --> COMPS["Comps Matrix Baseline<br/>Kernel Peer + Issuer"]
    FEAT --> LGB["Deterministic LightGBM<br/>Quantiles (alpha/2, 0.5, 1-alpha/2)"]
    COMPS --> BLEND["Validation-Blended<br/>Point + Quantiles"]
    LGB --> BLEND
    BLEND --> CAL["Conformal Calibration<br/>Split / Mondrian CQR / ACI"]
    CAL --> MAP["Monotone Price Mapping<br/>P_lo = Price(y_hi), P_hi = Price(y_lo)"]
    FEAT --> OOD["OOD Guard<br/>Mahalanobis + kNN + Width"]
    OOD --> VAL["Valuation Output<br/>(Price, Interval, Flag, Explanation)"]
    MAP --> VAL
```

## Quick Start (One-Command Run)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .

# Full 10-seed + 6-stress-scenario pipeline -> artifacts/
python -m valuation.cli run --all
```

Or via `Makefile`:
```bash
make install && make run
```

### Additional Commands
```bash
# Single-bond valuation
python -m valuation.cli value --isin SYN000123 --as-of 2025-06-30

# Latency, 10k-bond throughput, and memory benchmark -> artifacts/bench.json
python scripts/bench.py

# Test suite + coverage + linters
pytest -q --cov=src/valuation --cov-report=term-missing
ruff check src tests scripts
mypy src

# Render SUBMISSION.md from artifacts/metrics.json & artifacts/bench.json
python scripts/render_submission.py
```

### Docker
```bash
docker build -t yubi2 .
docker run --rm yubi2
```

## Expected Output
- `artifacts/metrics.json`: Deterministic multi-seed metrics, 95% confidence intervals, baseline ablations, reliability curve, 9-quantile pinball losses, per-bucket coverage, and 6 stress scenarios.
- `artifacts/report.html`: Standalone light/dark-safe HTML report with KPI cards, reliability diagram, coverage-by-bucket bars, interval width vs. staleness scatter, baseline table, and stress-scenario table.
- `artifacts/predictions.csv`: Per-trade and latent evaluation predictions for seed `101`.
- `artifacts/bench.json`: Single-bond `p50/p95/p99` latency, 10,000-bond batch throughput, training time, and peak memory.

## Folder Map
```text
.
├── .agents/rules/project.md    # Engineering invariants & rules
├── data/schema.md              # Real CSV input schema (bonds, trades, curves)
├── scripts/
│   ├── bench.py                # Latency, 10k throughput & memory benchmark
│   └── render_submission.py    # Template renderer for SUBMISSION.md (<800 words)
├── src/valuation/
│   ├── conventions.py          # Day counts, frequencies, calendars, settlement
│   ├── bond.py                 # Bond model & bullet/zero/amortizing/step-up/stub schedules
│   ├── pricing.py              # Street-convention price, Brent YTM, duration, convexity, DV01
│   ├── curve.py                # Variable-projection Nelson-Siegel-Svensson curve fit
│   ├── synthetic.py            # Seeded market simulator & CSV loader
│   ├── features.py             # Strictly causal (trade_date < as_of) feature store
│   ├── comps.py                # Kernel-weighted comparables baseline
│   ├── models.py               # Deterministic LightGBM quantile models + blending
│   ├── conformal.py            # Split CQR, Mondrian CQR, weighted CQR, ACI
│   ├── ood.py                  # Mahalanobis + k-NN + missingness + width guard
│   ├── valuer.py               # Public Valuer.fit / Valuer.value API
│   ├── metrics.py              # MAE, RMSE, PICP, MPIW, Winkler, pinball, reliability, CIs
│   ├── pipeline.py             # Multi-seed + stress runner & report.html builder
│   ├── cli.py                  # CLI: run | value | bench
│   └── api.py                  # FastAPI service: POST /value, GET /health
├── tests/                      # Unit, leakage, coverage, Hypothesis, determinism, API tests
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── requirements.lock
├── AI_AUDIT_LOG.md
├── DEFENSE.md
└── SUBMISSION.md
```
