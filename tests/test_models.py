"""Tests for comparables baseline and LightGBM quantile spread regression."""

from __future__ import annotations

import numpy as np

from valuation.comps import CompsBaseline
from valuation.features import build_feature_table, enrich_trades_with_spreads
from valuation.models import QuantileSpreadModel, pinball_loss
from valuation.synthetic import SimulatorConfig, simulate_market


def test_comps_and_quantile_model_determinism_and_non_crossing() -> None:
    ds = simulate_market(SimulatorConfig(seed=17, n_bonds=200, n_issuers=25, n_days=100))
    records = enrich_trades_with_spreads(ds.trades, ds.bonds, ds.curves)
    df, y, _ = build_feature_table(records)

    split = int(0.75 * len(df))
    x_tr, y_tr = df.iloc[:split], y[:split]
    x_te, y_te = df.iloc[split:], y[split:]

    comps = CompsBaseline().fit(x_tr, y_tr)
    c_lo, c_pt, c_hi = comps.predict_interval(x_te, alpha=0.10)
    assert np.all(c_lo <= c_pt)
    assert np.all(c_pt <= c_hi)

    m1 = QuantileSpreadModel(alpha=0.10, seed=42, n_estimators=80).fit(x_tr, y_tr)
    m2 = QuantileSpreadModel(alpha=0.10, seed=42, n_estimators=80).fit(x_tr, y_tr)

    q_lo1, pt1, q_hi1 = m1.predict_quantiles(x_te)
    q_lo2, pt2, q_hi2 = m2.predict_quantiles(x_te)

    np.testing.assert_array_equal(q_lo1, q_lo2)
    np.testing.assert_array_equal(pt1, pt2)
    np.testing.assert_array_equal(q_hi1, q_hi2)
    assert np.all(q_lo1 <= pt1)
    assert np.all(pt1 <= q_hi1)

    # Pinball loss is strictly non-negative and model beats naive median constant
    naive_med = np.full_like(y_te, float(np.median(y_tr)))
    assert pinball_loss(y_te, pt1, 0.5) < pinball_loss(y_te, naive_med, 0.5)
