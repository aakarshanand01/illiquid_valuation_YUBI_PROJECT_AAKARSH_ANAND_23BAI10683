"""Empirical finite-sample coverage tests on simulated exchangeable and regime-shifted data."""

from __future__ import annotations

import numpy as np

from valuation.conformal import (
    AdaptiveConformalInference,
    MondrianCQR,
    SplitCQR,
    mondrian_group_key,
)
from valuation.features import build_feature_table, enrich_trades_with_spreads
from valuation.models import QuantileSpreadModel
from valuation.synthetic import SimulatorConfig, simulate_market


def test_empirical_coverage_on_simulated_data_across_alphas() -> None:
    ds = simulate_market(SimulatorConfig(seed=31, n_bonds=500, n_issuers=40, n_days=180))
    records = enrich_trades_with_spreads(ds.trades, ds.bonds, ds.curves)
    df, y, _ = build_feature_table(records)

    dates = np.array([r.trade.trade_date for r in records])
    tr_mask = dates <= ds.train_end_date
    cal_mask = (dates >= ds.cal_start_date) & (dates <= ds.cal_end_date)
    te_mask = dates >= ds.test_start_date

    model = QuantileSpreadModel(alpha=0.10, seed=31, n_estimators=100).fit(
        df.loc[tr_mask], y[tr_mask]
    )
    q_lo_c, _, q_hi_c = model.predict_quantiles(df.loc[cal_mask])
    q_lo_t, pt_t, q_hi_t = model.predict_quantiles(df.loc[te_mask])

    cqr = SplitCQR().fit(y[cal_mask], q_lo_c, q_hi_c)
    for alpha in (0.20, 0.10, 0.05):
        lo, _, hi = cqr.predict(q_lo_t, pt_t, q_hi_t, alpha=alpha)
        cov = float(np.mean((y[te_mask] >= lo) & (y[te_mask] <= hi)))
        assert cov >= (1.0 - alpha) - 0.03

    # Mondrian CQR per-group check for groups with >= 30 test points and no fallback
    cal_groups = [
        mondrian_group_key(r.bond.rating, r.bond.amount_outstanding)
        for r, m in zip(records, cal_mask, strict=True)
        if m
    ]
    te_groups = [
        mondrian_group_key(r.bond.rating, r.bond.amount_outstanding)
        for r, m in zip(records, te_mask, strict=True)
        if m
    ]
    mcqr = MondrianCQR(min_group_size=30).fit(y[cal_mask], q_lo_c, q_hi_c, cal_groups)
    m_lo, _, m_hi = mcqr.predict(q_lo_t, pt_t, q_hi_t, te_groups, alpha=0.10)
    m_cov = (y[te_mask] >= m_lo) & (y[te_mask] <= m_hi)

    for grp in set(te_groups):
        if grp in mcqr.fallback_groups_:
            continue
        idx = [i for i, g in enumerate(te_groups) if g == grp]
        if len(idx) >= 50:
            grp_cov = float(np.mean(m_cov[idx]))
            assert abs(grp_cov - 0.90) <= 0.08


def test_aci_vs_static_cqr_under_regime_shift() -> None:
    ds = simulate_market(
        SimulatorConfig(
            seed=44,
            n_bonds=400,
            n_issuers=30,
            n_days=220,
            regime_shift_day=180,
            regime_shift_bps=150.0,
        )
    )
    records = enrich_trades_with_spreads(ds.trades, ds.bonds, ds.curves)
    df, y, _ = build_feature_table(records)
    dates = np.array([r.trade.trade_date for r in records])

    tr_mask = dates <= ds.train_end_date
    cal_mask = (dates >= ds.cal_start_date) & (dates <= ds.cal_end_date)
    te_mask = dates >= ds.test_start_date

    model = QuantileSpreadModel(alpha=0.10, seed=44, n_estimators=90).fit(
        df.loc[tr_mask], y[tr_mask]
    )
    q_lo_c, _, q_hi_c = model.predict_quantiles(df.loc[cal_mask])
    q_lo_t, pt_t, q_hi_t = model.predict_quantiles(df.loc[te_mask])

    cqr = SplitCQR().fit(y[cal_mask], q_lo_c, q_hi_c)
    s_lo, _, s_hi = cqr.predict(q_lo_t, pt_t, q_hi_t, alpha=0.10)

    aci = AdaptiveConformalInference(alpha=0.10, gamma=0.08, window_size=200).initialize(
        cqr.scores_
    )
    _, _, _, aci_cov = aci.run_online(y[te_mask], q_lo_t, pt_t, q_hi_t)

    shift_date = ds.business_days[180]
    te_dates = dates[te_mask]
    post_mask = te_dates >= shift_date

    y_post = y[te_mask][post_mask]
    s_cov_post = (y_post >= s_lo[post_mask]) & (y_post <= s_hi[post_mask])
    static_post_miscov = 1.0 - float(np.mean(s_cov_post))
    aci_post_miscov = 1.0 - float(np.mean(aci_cov[post_mask]))

    assert abs(aci_post_miscov - 0.10) <= 0.03
    assert static_post_miscov > aci_post_miscov + 0.05
