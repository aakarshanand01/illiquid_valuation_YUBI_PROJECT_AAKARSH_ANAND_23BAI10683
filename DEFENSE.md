# Technical Defense & Interview Preparation

## 1. Derivation of the CQR Finite-Sample Coverage Guarantee
Let $(X_1, S_1), \dots, (X_n, S_n), (X_{n+1}, S_{n+1})$ be exchangeable calibration and test pairs, and let $\hat{q}_{\text{lo}}, \hat{q}_{\text{hi}}$ be quantile estimators fitted on an independent training split.
1. Define the signed conformity score $E_i = \max(\hat{q}_{\text{lo}}(X_i) - S_i,\; S_i - \hat{q}_{\text{hi}}(X_i))$ for $i = 1, \dots, n+1$.
2. Note that $S_{n+1} \in [\hat{q}_{\text{lo}}(X_{n+1}) - Q,\; \hat{q}_{\text{hi}}(X_{n+1}) + Q] \iff E_{n+1} \le Q$.
3. Because the training models are fixed before inspecting calibration/test data, $(E_1, \dots, E_n, E_{n+1})$ are exchangeable random variables.
4. Let $Q = E_{(\lceil (n+1)(1-\alpha) \rceil)}$ be the $\lceil (n+1)(1-\alpha) \rceil$-th smallest value among $\{E_1, \dots, E_n\}$.
5. By exchangeability, the rank of $E_{n+1}$ among $\{E_1, \dots, E_{n+1}\}$ is stochastically dominated by $\text{Uniform}\{1, \dots, n+1\}$ (exact uniform when ties have probability 0).
6. Therefore, $\mathbb{P}(E_{n+1} \le Q) \ge \frac{\lceil (n+1)(1-\alpha) \rceil}{n+1} \ge 1 - \alpha$ for **any** sample size $n$ and **any** distribution.
7. Upper bound (under no-ties assumption): $\mathbb{P}(E_{n+1} \le Q) < 1 - \alpha + \frac{1}{n+1}$, so coverage is tight rather than overly conservative.
8. Unlike standard split conformal with constant residual width $2Q$, CQR inherits heteroscedastic local width $\hat{q}_{\text{hi}}(x) - \hat{q}_{\text{lo}}(x)$ from the quantile regressors.
9. In `conformal.py`, `conformal_quantile` implements exact order-statistic indexing `k = ceil((n + 1) * (1 - alpha))`.
10. When $\lceil (n+1)(1-\alpha) \rceil > n$ (e.g. tiny groups or $\alpha_t \le 0$ in ACI), Mondrian falls back to pooled $Q$ and ACI smoothly extends above $\max(E_i)$.

---

## 2. Adaptive Conformal Inference (ACI): Motivation, Failure Modes, and $\gamma$ Trade-off
- **Why ACI**: Exchangeability fails in bond markets during macro shocks, credit crises, or liquidity droughts. Static Split/Mondrian CQR holds a fixed $Q$ from historical calibration and under-covers until retrained.
- **Update rule**: $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, where $\text{err}_t = \mathbb{1}\{S_t \notin [\hat{L}_t, \hat{U}_t]\}$.
- **Long-run coverage telescope**: Summing over $T$ steps gives $\frac{1}{T}\sum_{t=1}^T \text{err}_t - \alpha = \frac{\alpha_1 - \alpha_{T+1}}{\gamma T}$. Whenever $\alpha_t$ remains bounded in $[-\gamma, 1+\gamma]$ (expanding interval width smoothly when $\alpha_t \le \frac{1}{n+1}$), average miscoverage converges to $\alpha$ at rate $O(1/(\gamma T))$ regardless of distribution drift.
- **When ACI fails**:
  1. **Feedback delay**: ACI requires observing realized trade spreads $S_t$; for bonds that never trade for months, realized $\text{err}_t$ only arrives from liquid/traded instruments, not truly frozen names.
  2. **Oscillation at large $\gamma$**: If $\gamma$ is too large (e.g. `0.30`), $\alpha_t$ swings violently between $\le 0$ (huge intervals) and $\ge 1$ (empty/degenerate intervals), inflating Winkler score.
  3. **Slow recovery at tiny $\gamma$**: If $\gamma$ is too small (e.g. `0.005`), recovery after a $+150$ bps shock takes hundreds of trades.
- **Choice of $\gamma = 0.08$**: Balances $\sim 15$-trade adaptation lag after a shock against low steady-state variance in $\alpha_t$, paired with a rolling 300-trade conformity score window (`window_size=300`).

---

## 3. Why Model Spread Space Instead of Clean Price Space, and Exact Mapping
- **Why spread space**: Clean prices embed deterministic pull-to-par drift, coupon differences, and daily benchmark Treasury rate moves $r_t(T)$. A 5-year 2% coupon bond and a 5-year 7% coupon bond from the same issuer have wildly different clean prices (\$85 vs \$108) yet nearly identical credit spreads $s = y - r(T)$. Modeling $s$ removes duration scaling and rate variance from the regression target.
- **Exact coverage preservation in price space**: For any bond with strictly positive cash flows and $y > -m$, dirty and clean price $P(y)$ are strictly decreasing and continuous in yield $y = r(T) + s / 10^4$. Therefore:
  $$s \in [s_{\text{lo}}, s_{\text{hi}}] \iff y \in [r(T) + s_{\text{lo}}/10^4,\; r(T) + s_{\text{hi}}/10^4] \iff P(y) \in [P(y_{\text{hi}}),\; P(y_{\text{lo}})].$$
  Hence $\mathbb{P}(P \in [P_{\text{lo}}, P_{\text{hi}}]) = \mathbb{P}(s \in [s_{\text{lo}}, s_{\text{hi}}]) \ge 1 - \alpha$ **with zero approximation error**.

---

## 4. Pinball Loss and Quantile Crossing Resolution
- **Pinball (check) loss** at quantile $\tau \in (0, 1)$:
  $$\ell_\tau(y, \hat{q}) = \max\big(\tau(y - \hat{q}),\; (\tau - 1)(y - \hat{q})\big).$$
  Its population minimizer is the conditional $\tau$-quantile $F_{Y|X}^{-1}(\tau)$.
- **Why quantile crossing occurs**: Fitting separate gradient-boosted trees for $\tau = 0.05, 0.50, 0.95$ optimizes three independent empirical objectives; in sparse feature regions, $\hat{q}_{0.05}(x) > \hat{q}_{0.50}(x)$ or $\hat{q}_{0.50}(x) > \hat{q}_{0.95}(x)$ can occur.
- **Fix by sorting / clamping**: Sorting $(\hat{q}_{\text{lo}}, \hat{s}_{\text{pt}}, \hat{q}_{\text{hi}})$ (Chernozhukov et al., 2010 rearrangement) strictly enforces non-crossing without worsening pinball loss (by rearrangement inequality) and preserves monotonicity in $Q$ during CQR (`enforce_non_crossing` clamps `lo = min(lo, pt)`, `hi = max(hi, pt)`).

---

## 5. Leakage Prevention & Purge Gap Reasoning
- **Strict causality**: `PointInTimeFeatureStore` in `src/valuation/features.py` processes trades in ascending `(trade_date, trade_id)` order. On date `d`, ALL queries for date `d` run **before** any trade on date `d` is ingested (`trade_date < as_of`). Even intraday/same-day trades cannot leak into peers or market spread factors.
- **Purge gap**: Rolling features (`peer_comp_spread_bps`, `trade_count_30d`, `ewma_bond_spread_bps`) depend on a lookback window (`lookback_days = 45`, `purge_gap_days = 30`). Placing a 30-business-day purge gap between the end of `train` and the start of `calibration` prevents serially correlated macro/market regimes and overlapping trade windows from inflating calibration conformity scores' apparent precision.

---

## 6. Live-Modification Playbook

| Requested Change | Exact Files & Symbols to Modify | Implementation Steps |
|---|---|---|
| **1. Change `alpha` from `0.10` to `0.02`** | `src/valuation/valuer.py` (`Valuer.alpha`, `Valuer.value(..., alpha=0.02)`), `src/valuation/pipeline.py` (`QuantileSpreadModel(alpha=0.02)`, `AdaptiveConformalInference(alpha=0.02)`), `src/valuation/cli.py` (`--alpha`) | Pass `alpha=0.02` at inference for instant recalibration if base quantiles are fixed, or retrain `QuantileSpreadModel(alpha=0.02)` (`q_lo=0.01`, `q_hi=0.99`) and increase `cal` size (`n_cal >= 500`) so `ceil((n+1)*0.98)` has stable tail resolution. |
| **2. Add Floating-Rate Notes (FRNs)** | `src/valuation/bond.py` (`CouponType.FRN`, `index_curve`, `quoted_margin_bps`), `src/valuation/pricing.py` (`dirty_price_from_yield` / `discount_margin`), `src/valuation/features.py` | Project forward coupons from NSS forward curve $f(t_i, t_{i+1}) + \text{DM}$, discount by $f + \text{DM}$, solve for Discount Margin instead of fixed YTM, and add `coupon_type` feature. |
| **3. New asset class: Government Securities (G-secs)** | `src/valuation/conventions.py` (`DayCount.ACT_ACT_ISDA`, `T+1`), `src/valuation/curve.py`, `src/valuation/features.py` | Set sovereign `RATING_BASE_SPREAD_BPS = 0` (model liquidity/on-the-run vs off-the-run spread to NSS curve in bps, e.g. `[-15, +15]` bps), tighten `OODDetector` `width_threshold_bps_`, and add `is_on_the_run` feature. |
| **4. Sudden spread shock** | `src/valuation/valuer.py` (`Valuer.calibration_mode`), `src/valuation/conformal.py` (`AdaptiveConformalInference.gamma`, `window_size`, `SplitCQR(..., decay_half_life_days)`) | Switch production inference from static `MondrianCQR` to `AdaptiveConformalInference(gamma=0.10, window_size=200)` or `weighted` CQR (`decay_half_life_days=14`), and trigger rapid daily recalibration on recent trades. |
| **5. 10x bond universe (30k bonds)** | `src/valuation/features.py` (`PointInTimeFeatureStore._eval_snapshot`), `src/valuation/conformal.py`, `src/valuation/pipeline.py` | Replace linear peer scan with `sklearn.neighbors.BallTree` per `(rating, sector)` rebuilt once daily, persist daily model weights weekly while refreshing CQR calibration daily, and pre-aggregate issuer stats. |
| **6. Replace LightGBM with linear model** | `src/valuation/models.py` (`_make_lgb_quantile`, `QuantileSpreadModel`) | Swap `lgb.LGBMRegressor(objective="quantile")` for `sklearn.linear_model.QuantileRegressor(alpha=0.01, solver="highs")` wrapped in `Pipeline([SimpleImputer(strategy="median"), StandardScaler()])` to handle NaNs. |
| **7. Require per-sector coverage guarantee** | `src/valuation/conformal.py` (`mondrian_group_key`, `MondrianCQR`), `src/valuation/valuer.py` | Change `mondrian_group_key` to `(bond.sector, bond.rating)` or `(bond.sector, liquidity_bucket(bond.amount_outstanding))`, and add hierarchical shrinkage toward pooled $Q$ when `n_g < min_group_size`. |
| **8. Add monotone constraints** | `src/valuation/models.py` (`_make_lgb_quantile`) | Pass `monotone_constraints` vector aligned with `FEATURE_COLUMNS`: `+1` for `rating_ordinal` and `staleness_days`, `-1` for `log_amount_outstanding` (smaller issues demand wider spreads). |
| **9. Add stale quote rejection** | `src/valuation/features.py` (`build_row`), `src/valuation/ood.py` (`OODDetector.evaluate_batch`) | Add configurable `max_staleness_days` (e.g. `180.0`) in `OODDetector`; reject or flag `LOW_CONFIDENCE` with reason `"stale_quote_exceeds_limit"` when `staleness_days > max_staleness_days` or `np.isnan(staleness_days)` with `peer_count == 0`. |

---

## 7. 25 Likely Interview Questions & Concise Answers

1. **Why conformal prediction instead of LightGBM quantile regression alone?**
   Raw LightGBM quantile regression is asymptotic and routinely under-covers out-of-sample (`~87.4%` vs `90%` nominal in our 10-seed benchmark). CQR adds a single finite-sample rank shift $Q$ guaranteeing $\ge 1-\alpha$ marginal coverage without distributional assumptions.
2. **What exact assumption does Split CQR require?**
   Exchangeability of $(X_i, Y_i)$ across the calibration and test sets (weaker than i.i.d.).
3. **Why use signed conformity scores $E_i = \max(q_{\text{lo}} - s_i, s_i - q_{\text{hi}})$ rather than $|s_i - \hat{s}_i|$?**
   Signed CQR scores can be negative when raw intervals are already conservative, shrinking overly wide bands while expanding under-covering bands, and preserving asymmetric upper/lower tails.
4. **Why does CQR beat constant-width split conformal on bond spreads?**
   Corporate spreads are strongly heteroscedastic: B-rated illiquid bonds have 4–5x wider residual dispersion than AAA liquid bonds. CQR adapts width locally via $(q_{\text{lo}}(x), q_{\text{hi}}(x))$.
5. **What is the difference between marginal and conditional coverage?**
   Marginal coverage averages over all $X$: $\mathbb{P}(Y \in C(X)) \ge 1-\alpha$. Conditional coverage demands $\mathbb{P}(Y \in C(X) \mid X=x) \ge 1-\alpha$ for every $x$, which is impossible distribution-free for continuous $X$ without infinite width (Barber et al., 2021). Mondrian CQR achieves exact finite-sample coverage conditional on discrete `(rating, liquidity)` buckets.
6. **Why set `min_group_size = 30` in Mondrian CQR?**
   With $n_g < 30$ at $\alpha = 0.10$, the order statistic $\lceil (n_g+1)\cdot 0.9 \rceil$ sits at or near the sample maximum, producing erratic, noisy quantiles. Falling back to pooled $Q$ and logging `fallback_groups_` prevents tail blow-up.
7. **How do you guarantee intervals widen monotonically as $\alpha$ shrinks?**
   We fix the trained base quantiles `(q_lo, q_hi)` and compute $Q(\alpha)$ from the same calibration conformity scores; since $k(\alpha)$ is non-increasing in $\alpha$, $Q(\alpha_2) \ge Q(\alpha_1)$ for $\alpha_2 < \alpha_1$ holds pointwise for every bond.
8. **How do you resolve quantile crossing after CQR?**
   `enforce_non_crossing` sets `lo = min(q_lo - Q, point)` and `hi = max(q_hi + Q, point)`, preserving monotonicity in $Q$ while guaranteeing `price_lo <= price <= price_hi`.
9. **Why is clean price strictly decreasing in yield?**
   Each future cash flow $CF_i > 0$ has derivative $\frac{d}{dy} CF_i (1+y/m)^{-t_i m} = -t_i CF_i (1+y/m)^{-t_i m - 1} < 0$ for all $y > -m$.
10. **Why Brent's method (`brentq`) instead of Newton-Raphson for YTM?**
    `brentq` guarantees superlinear convergence inside a valid bracket without needing derivative safeguards near flat/distressed prices, achieving `< 1e-12` price round-trip error.
11. **Why use `30/360 US` vs `ACT/ACT ISDA` in corporate vs sovereign pricing?**
    US corporate/agency bonds quote accrued interest under `30/360 US` (with Feb EOM adjustment), whereas sovereigns and cross-year swaps use `ACT/ACT ISDA` splitting exact leap/non-leap year fractions across Dec 31 boundaries.
12. **How do you handle a short first coupon stub in pricing?**
    For a stub period `[issue_date, first_coupon_date]`, the coupon amount uses `year_fraction(accrual_start, accrual_end, day_count)` instead of `1/frequency`, and discounting time `w` reflects actual remaining fraction `(period_yf - accrued_yf) * m`.
13. **Why variable projection in Nelson-Siegel-Svensson fitting?**
    Fixing $(\tau_1, \tau_2)$ makes NSS linear in $(\beta_0, \beta_1, \beta_2, \beta_3)$, solved via a 4x4 ridge-stabilized OLS. Optimizing only 2D $(\tau_1, \tau_2)$ eliminates flat 6D ridges and converges ~100x faster.
14. **Why does our simulator include Student-$t$ ($\text{df}=4$) noise and 1% bad prints?**
    Real TRACE/market bond prints exhibit heavy tails and fat-finger/stale-report outliers. Gaussian residual intervals overfit or blow up; CQR + Winsorized peer medians stay robust.
15. **How did you prevent data leakage in `features.py`?**
    Every trade on date `d` is scored **before** any trade on date `d` enters `PointInTimeFeatureStore`, verified by shuffling all future trades `>= t` and asserting byte-identical features `<= t`.
16. **Why include a 30-day purge gap between train and calibration?**
    Peer kernel features look back 30–45 days; without a purge gap, calibration points right after `train_end` share overlapping market/peer windows with training targets.
17. **What happens in `Valuer.value` if a bond has never traded before?**
    `has_prior_trade=0`, `staleness_days=NaN`, `last_bond_spread_bps=NaN`. LightGBM routes `NaN` natively, Comps relies on `(rating, sector)` peers and issuer residual, and `OODDetector` flags `LOW_CONFIDENCE` if peers are also absent.
18. **How does `OODDetector` avoid silent mispricing on out-of-distribution bonds?**
    It flags `LOW_CONFIDENCE` whenever k-NN distance, Ledoit-Wolf Mahalanobis distance, feature missingness (`>25%` core / `>40%` all), unknown categories, zero peer+trade support, or calibrated width exceeds training/calibration thresholds.
19. **Why did we avoid putting `datetime.now()` or latencies inside `metrics.json`?**
    To guarantee byte-identical SHA-256 `metrics.json` hashes across repeated runs with the same seed; timings live separately in `artifacts/bench.json`.
20. **What is the Winkler interval score and why report it alongside PICP?**
    $W = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+$. PICP alone can be gamed by infinitely wide intervals; Winkler rewards sharpness while heavily penalizing misses by $2/\alpha$.
21. **Why does LightGBM beat the Comps baseline by ~20% MAE?**
    Comps uses a fixed hand-crafted kernel over `(ttm, size, age)`, whereas LightGBM learns nonlinear interactions between maturity slope, coupon, seniority, staleness, peer dispersion, and market regime.
22. **Why does static CQR fail under a `+150 bps` regime shift while ACI recovers?**
    Even though causal peer features absorb level shifts within several days, calibration conformity scores $E_i$ underestimate jump-transition residuals; ACI lowers $\alpha_t$ immediately upon misses and restores post-shift coverage to `~90.0%`.
23. **How do you achieve `3.7 ms` p50 single-bond latency and `>5,000 bonds/s` batch throughput?**
    By caching per-day peer NumPy snapshots in `PointInTimeFeatureStore`, LRU-caching causal stores by `as_of`, scalarizing NSS evaluation (`math.exp`), and pinning `OMP_NUM_THREADS=1` across workers.
24. **What breaks first at 10x scale (30,000 bonds)?**
    Exact peer-bucket array scans and daily full-universe LightGBM retraining; solved with daily `BallTree`/FAISS indices, weekly model refits + daily conformal recalibration, and hierarchical Mondrian shrinkage.
25. **Why `float64` internally and `Decimal` only at I/O boundaries?**
    `float64` provides vectorized BLAS/NumPy speed and ~15 digits of precision (well below `1e-9` YTM tolerance), whereas `Decimal` at serialization avoids binary-float rounding artifacts in reported prices.

---

## 8. Honest Limitations
1. **Synthetic Ground Truth Dependence**: Latent fair value in un-traded bonds is inherently unobservable in real markets; while our simulator incorporates fat-tailed Student-$t$ noise, bad prints, AR(1) curves, and Poisson illiquidity, real microstructure (dealer inventory skew, auction clustering, callable/convertible optionality) is richer.
2. **Real-Time ACI Feedback Lag**: ACI assumes timely observation of trade prints to compute $\text{err}_t$. In truly frozen distressed credits where zero trades print for quarters, ACI updates rely on proxy/liquid-peer residuals rather than the frozen bond itself.
3. **No Embedded Optionality**: Current cash-flow schedules support bullet, zero, amortizing, step-up, and stub periods, but not callable/putable OAS lattice pricing or floating-rate resets.
4. **Windows Docker Absence**: `Dockerfile` targets `python:3.11.9-slim` with pinned `requirements.txt`; Docker runtime was not executed locally because `docker` is not installed on this Windows host.
