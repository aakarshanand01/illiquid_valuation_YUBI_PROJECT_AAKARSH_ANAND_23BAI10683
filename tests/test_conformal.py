"""Unit tests for Split CQR, Mondrian CQR, recency-weighted CQR, and ACI."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from valuation.conformal import (
    AdaptiveConformalInference,
    MondrianCQR,
    SplitCQR,
    conformal_quantile,
    mondrian_group_key,
)


def test_split_cqr_alpha_nesting_and_non_crossing() -> None:
    rng = np.random.default_rng(123)
    n_cal = 500
    y_cal = rng.normal(100.0, 20.0, size=n_cal)
    q_lo_cal = np.full(n_cal, 88.0)
    q_hi_cal = np.full(n_cal, 112.0)

    cqr = SplitCQR().fit(y_cal, q_lo_cal, q_hi_cal)
    n_test = 100
    q_lo = np.full(n_test, 90.0)
    pt = np.full(n_test, 100.0)
    q_hi = np.full(n_test, 110.0)

    lo_20, pt_20, hi_20 = cqr.predict(q_lo, pt, q_hi, alpha=0.20)
    lo_10, pt_10, hi_10 = cqr.predict(q_lo, pt, q_hi, alpha=0.10)
    lo_05, pt_05, hi_05 = cqr.predict(q_lo, pt, q_hi, alpha=0.05)

    # Lower alpha => strictly superset interval & no crossing
    assert np.all(lo_05 <= lo_10)
    assert np.all(lo_10 <= lo_20)
    assert np.all(lo_20 <= pt_20)
    assert np.all(pt_20 <= hi_20)
    assert np.all(hi_20 <= hi_10)
    assert np.all(hi_10 <= hi_05)


def test_mondrian_cqr_group_fallback_tracking() -> None:
    rng = np.random.default_rng(7)
    y_cal = np.concatenate([rng.normal(0.0, 5.0, 100), rng.normal(0.0, 40.0, 12)])
    q_lo = np.full_like(y_cal, -5.0)
    q_hi = np.full_like(y_cal, 5.0)
    groups = [("AAA", "LIQUID")] * 100 + [("B", "ILLIQUID")] * 12

    mcqr = MondrianCQR(min_group_size=30).fit(y_cal, q_lo, q_hi, groups)
    assert ("B", "ILLIQUID") in mcqr.fallback_groups_
    assert ("AAA", "LIQUID") not in mcqr.fallback_groups_

    q_aaa, fb_aaa = mcqr.correction_for_group(("AAA", "LIQUID"), alpha=0.10)
    q_b, fb_b = mcqr.correction_for_group(("B", "ILLIQUID"), alpha=0.10)
    assert fb_aaa is False
    assert fb_b is True
    assert q_b == conformal_quantile(mcqr.pooled_scores_, alpha=0.10)
    assert q_aaa < q_b


def test_recency_weighted_cqr_responds_to_recent_shift() -> None:
    d0 = date(2025, 1, 1)
    cal_dates = [d0 + timedelta(days=i) for i in range(100)]
    y_cal = np.concatenate([np.zeros(95), np.full(5, 60.0)])
    q_lo = np.full(100, -10.0)
    q_hi = np.full(100, 10.0)

    cqr_unweighted = SplitCQR().fit(y_cal, q_lo, q_hi)
    cqr_weighted = SplitCQR().fit(y_cal, q_lo, q_hi, cal_dates=cal_dates, decay_half_life_days=15.0)
    assert cqr_weighted.correction(0.10) > cqr_unweighted.correction(0.10)
    assert mondrian_group_key("BBB", 200_000_000.0) == ("BBB", "MEDIUM")


def test_aci_recovers_after_regime_shift() -> None:
    rng = np.random.default_rng(2025)
    cal_scores = np.abs(rng.normal(0.0, 10.0, size=300)) - 10.0
    aci = AdaptiveConformalInference(alpha=0.10, gamma=0.08, window_size=250).initialize(cal_scores)

    # Pre-shift (500 steps) + sudden +150 bps regime shift (1200 steps)
    n_pre, n_post = 500, 1200
    y_stream = np.concatenate(
        [rng.normal(0.0, 10.0, n_pre), rng.normal(150.0, 12.0, n_post)]
    )
    q_lo = np.full(n_pre + n_post, -12.0)
    pt = np.zeros(n_pre + n_post)
    q_hi = np.full(n_pre + n_post, 12.0)

    _, _, _, cov = aci.run_online(y_stream, q_lo, pt, q_hi)
    post_miscov = 1.0 - float(np.mean(cov[n_pre:]))
    assert abs(post_miscov - 0.10) <= 0.02
