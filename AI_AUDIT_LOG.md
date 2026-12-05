# AI Assistance Audit Log

This log records genuine implementation defects encountered during development (failing tests, mathematical errors, data leakage, or edge-case bugs), including symptom, root cause, and verified fix.

<!-- Entries appended chronologically during Phases 1-7 -->

## 1. Phase 2: Split Index Out-of-Bounds on Short Simulation Horizons (`synthetic.py`)
- **Symptom**: `test_simulator_seeded_reproducibility` raised `IndexError: tuple index out of range` at `bdays[cal_start_idx]` when simulating `n_days=60` with default `purge_gap_days=30`.
- **Root Cause**: `cal_start_idx = train_end_idx + cfg.purge_gap_days` assumed `n_days` was large enough that `0.6 * n_days + 30 < n_days`, which fails whenever `n_days <= 75`.
- **Fix**: Clamped `eff_purge = min(cfg.purge_gap_days, max(0, cfg.n_days - train_end_idx - 2))` and bounded `cal_start_idx`, `cal_end_idx`, and `test_start_idx` within `[1, n_days - 1]` while preserving full 30-day purge gap for `n_days=750`.

## 2. Phase 6: Regime-Shift Stress Test Placed Before Test Split & O(N*W) Feature Bottleneck
- **Symptom**: `test_stress_scenarios_robustness_and_aci_recovery` failed with `Mean of empty slice` warning and `post_shift_split_picp = 0.974`, while `build_feature_table` took 69s on 64,745 trades.
- **Root Cause**: (a) `regime_shift_day=140` on `n_days=180` occurred before `test_start_idx=144`, leaving `pre_m` empty and allowing causal peer features 4 days to absorb the level shift before test evaluation; (b) `PointInTimeFeatureStore` rebuilt Python deques into NumPy arrays inside every trade query instead of caching daily bucket snapshots.
- **Fix**: (a) Set `regime_shift_day=152` inside the `[144, 179]` test window; (b) introduced per-day vectorized `_PeerSnapshot` and `_mkt_cache` caches (invalidated on `ingest_record`), cutting feature build time from ~69s to ~1.5s.

## 3. Phase 6: Single-Bond Valuation Replayed Full Trade History on Last Date (`valuer.py`)
- **Symptom**: `scripts/bench.py` reported `single_bond_latency_ms.p50 = 3070.16 ms` when valuing a bond at `ds.business_days[-1]`.
- **Root Cause**: `_causal_store_for_date` only returned `self.feature_store_` when `as_of > self.records_[-1].trade.trade_date`; when `as_of == last_trade_date`, it rebuilt a fresh `PointInTimeFeatureStore` across all ~65,000 records on every `value()` call.
- **Fix**: Added an LRU-bounded `_causal_store_cache` keyed by `as_of` inside `Valuer`, plus `kd_tree` reference subsampling in `OODDetector`, reducing single-bond latency to single-digit milliseconds.

## 4. Phase 7: Elevated OOD Flag Rate from In-Sample Self-Neighbor Bias (`ood.py`)
- **Symptom**: `metrics.json` showed `ood_flag_rate = 0.2447` (24.5%) on normal test trades despite `distance_quantile = 0.99`.
- **Root Cause**: `NearestNeighbors.kneighbors(z_ref)` included each training point itself at distance `0.0` (shrinking training k-NN distance thresholds artificially below out-of-sample 5-NN distances), and `OOD_NUMERIC_COLS` included the drifting daily `market_spread_factor_bps`.
- **Fix**: Queried `k + 1` neighbors on `z_ref` and dropped column `0` (`dists_plus[:, 1:]`), and restricted `OOD_NUMERIC_COLS` to stationary structural/dispersion features with `distance_quantile = 0.995`.




