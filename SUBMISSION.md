# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name**: AAKARSH ANAND
- **Institution & Roll**: VIT BHOPAL UNIVERSITY | 23BAI10683
- **GitHub URL**: https://github.com/aakarshanand01/YUBI_challenge-2_illiquid_valuationAakarshAnand_23BAI10683
- **Target Commit Hash**: See frozen tag `v1.0-submission` (SHA submitted on portal)

## 1. Problem Definition
Illiquid fixed-income instruments trade infrequently, leaving mark-to-market desks without executable quotes. We output a point clean price $P$, a finite-sample, distribution-free calibrated interval $[P_{\text{lo}}, P_{\text{hi}}]$ covering the executable price with probability $\ge 1-\alpha$ on time-ordered out-of-sample data, and an out-of-distribution (`LOW_CONFIDENCE`) abstain flag.

## 2. Solution Approach
Querying `Valuer.value(bond, as_of)` via CLI or `POST /value` executes five causal stages:
1. Fit daily Nelson-Siegel-Svensson (NSS) risk-free benchmark curve $r(t)$.
2. Invert observed prices via Brent root-finding to YTM and spread $s = y - r(T)$ (bps).
3. Build strictly causal (`trade_date < as_of`) bond, peer-kernel, issuer-residual, and market-factor features.
4. Train deterministic LightGBM quantiles (`alpha/2`, `0.5`, `1-alpha/2`) blended with matrix-pricing comps.
5. Calibrate intervals via Split/Mondrian Conformalized Quantile Regression (CQR) and Adaptive Conformal Inference (ACI), mapping endpoints monotonically to prices.

**Trade-offs**: Modeling spread removes pull-to-par and rate drift; CQR captures heteroscedasticity without Gaussian assumptions; ACI restores coverage after regime shifts.

## 3. User Interface Design
- **Primary (`artifacts/report.html`)**: Light/dark-safe dashboard with KPIs, reliability diagram, rating/liquidity bars, width-vs-staleness scatter, 10-seed baselines, and stress diagnostics.
- **Secondary CLI**: `python -m valuation.cli value --isin SYN000123 --as-of 2025-06-30` prints JSON price, interval, spread, `confidence_flag`, and explanation.
- **Optional API**: FastAPI `POST /value` and `GET /health` with Pydantic validation.

## 4. System Architecture & Technical Approach
- **Bond Math (`conventions.py`, `bond.py`, `pricing.py`)**: Pure `float64` discounting (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`), bullet/zero/amortizing/step-up/stub schedules, `T+1`/`T+2` settlement, duration/convexity/DV01, `1e-9` YTM round-trip tolerance (`Decimal` at I/O).
- **Curve & Simulator (`curve.py`, `synthetic.py`)**: Variable-projection NSS fit + seeded 3,000-bond, 150-issuer, 750-day AR(1) simulator with Student-$t$ ($\text{df}=4$) heteroscedastic noise, 1% bad prints, and Poisson arrivals, plus real-CSV loader (`data/schema.md`).
- **Calibration & OOD (`conformal.py`, `ood.py`)**: Score $E_i = \max(q_{\text{lo}}(x_i)-s_i, s_i-q_{\text{hi}}(x_i))$ with $\lceil(n+1)(1-\alpha)\rceil/n$ quantile. Mondrian CQR groups by `(rating, liquidity)` with pooled fallback for $n_g < 30$. ACI updates $\alpha_{t+1}=\alpha_t+\gamma(\alpha-\text{err}_t)$. Monotone price mapping $P_{\text{lo}}=P(y_{\text{hi}}), P_{\text{hi}}=P(y_{\text{lo}})$ preserves coverage exactly. OOD combines Mahalanobis, $k$-NN, missingness, and width thresholds.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants**: `price_lo <= price <= price_hi`, smaller $\alpha$ yields superset intervals, zero leakage (`trade_date < as_of` + 30-day purge gap), and byte-identical `metrics.json` per seed.
- **Concurrency & Edge Cases**: Workers pin `OMP_NUM_THREADS=1`. Matured/invalid inputs raise typed `ValuationError` exceptions; missing features, zero-volume bonds, single-trade issuers, and empty groups flag `LOW_CONFIDENCE` without crashing.

## 6. Empirical Benchmarks & Performance Metrics
Env: Windows 11, Python 3.12.1, 8 logical cores, 7.73 GB RAM. Seeds `101..110` (3000 bonds, 64745 trades/seed; train/cal/test `38721/10465/13010`).

| Method (10-Seed Mean ± 95% CI) | Spread MAE (bps) | Price MAE | 90% PICP | 90% MPIW (bps) | Winkler |
|---|---:|---:|---:|---:|---:|
| Last-Trade Carry | 28.11 ± 3.41 | 1.536 | 0.907 | 134.4 | 222.4 |
| Comps + Gaussian | 24.99 ± 2.15 | 1.370 | 0.920 | 113.2 | 172.6 |
| LightGBM Raw | 20.03 ± 1.90 | 1.094 | 0.881 | 80.4 | 148.0 |
| Split CQR | 20.03 ± 1.90 | 1.094 | 0.888 | 82.5 | 148.3 |
| Mondrian CQR | 20.03 ± 1.90 | 1.094 | 0.887 | 83.5 | 148.4 |
| CQR + ACI | 20.03 ± 1.90 | 1.094 | 0.900 | 130.6 | 175.7 |

Mondrian CQR cuts spread MAE by **28.7%** vs carry and **19.8%** vs comps; 80/90/95% PICP `0.792/0.887/0.936`; OOD flag rate `6.08%`. Under `+150 bps` shift, Split CQR drops to `0.748` while ACI recovers to `0.900`. Benchmark: train `16.123s`, single-bond `p50=3.859ms`/`p99=7.029ms`, 10k-batch `5343.6 bonds/s`, peak RSS `293.34 MB`.

## 7. Trade-Off Analysis & Scalability Limits
- **10x Bottlenecks & Remedies**: Comps kernel $O(N_{\text{target}}\times N_{\text{peers}})$ $\to$ BallTree/FAISS ANN + issuer pre-aggregation; daily LightGBM retrain $\to$ daily calibration + weekly model refit; feature recomputation $\to$ streaming point-in-time store; Mondrian sparsity $\to$ hierarchical shrinkage.
- **Trade-offs**: Width vs coverage via $\alpha$/Mondrian buckets; GBM accuracy vs linear explainability; marginal vs conditional guarantees; simulator realism mitigated by configurable knobs and real-CSV loader.

## 8. AI Assistance Audit Log
AI tools scaffolded modules and tests; real failures are logged in [AI_AUDIT_LOG.md](AI_AUDIT_LOG.md). Specifically, `_causal_store_for_date` originally checked `as_of > last_date`, omitting `as_of == last_date` and replaying 65k trades per call (`p50=3,070 ms`); adding an LRU cache cut `p50` to `3.859 ms`. Also, `OODDetector` initially queried self-neighbors at distance `0`, inflating OOD flags to `24.5%`; dropping self-distances reduced false alarms cleanly.