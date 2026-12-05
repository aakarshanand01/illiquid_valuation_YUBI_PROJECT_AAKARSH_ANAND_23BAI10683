# AI Assistance Audit Log

This log records genuine implementation defects encountered during development (failing tests, mathematical errors, data leakage, or edge-case bugs), including symptom, root cause, and verified fix.

<!-- Entries appended chronologically during Phases 1-7 -->

## 1. Phase 2: Split Index Out-of-Bounds on Short Simulation Horizons (`synthetic.py`)
- **Symptom**: `test_simulator_seeded_reproducibility` raised `IndexError: tuple index out of range` at `bdays[cal_start_idx]` when simulating `n_days=60` with default `purge_gap_days=30`.
- **Root Cause**: `cal_start_idx = train_end_idx + cfg.purge_gap_days` assumed `n_days` was large enough that `0.6 * n_days + 30 < n_days`, which fails whenever `n_days <= 75`.
- **Fix**: Clamped `eff_purge = min(cfg.purge_gap_days, max(0, cfg.n_days - train_end_idx - 2))` and bounded `cal_start_idx`, `cal_end_idx`, and `test_start_idx` within `[1, n_days - 1]` while preserving full 30-day purge gap for `n_days=750`.

