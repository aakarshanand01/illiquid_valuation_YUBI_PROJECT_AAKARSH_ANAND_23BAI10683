"""Tests for Nelson-Siegel-Svensson curve fitting and seeded simulator reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from valuation.conventions import PricingConvergenceError
from valuation.curve import NSSParameters, evaluate_nss, fit_nss
from valuation.synthetic import SimulatorConfig, simulate_market


def test_nss_exact_recovery_and_small_t_limit() -> None:
    true_params = NSSParameters(
        beta0=0.045,
        beta1=-0.015,
        beta2=0.012,
        beta3=-0.008,
        tau1=1.4,
        tau2=5.2,
    )
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    yields = evaluate_nss(tenors, true_params)

    curve = fit_nss(tenors, yields)
    assert curve.fit_rmse_bps < 1e-4
    assert curve.rate(5.0) == pytest.approx(float(evaluate_nss(5.0, true_params)[0]), abs=1e-6)
    # Near zero maturity limit equals beta0 + beta1
    assert curve.rate(1e-6) == pytest.approx(true_params.beta0 + true_params.beta1, abs=1e-4)
    assert 0.0 < curve.discount_factor(10.0) < 1.0


def test_nss_invalid_inputs() -> None:
    with pytest.raises(PricingConvergenceError):
        fit_nss(np.array([1.0, 2.0]), np.array([0.04, 0.05]))
    with pytest.raises(PricingConvergenceError):
        fit_nss(np.array([-1.0, 1.0, 2.0, 5.0]), np.array([0.03, 0.04, 0.04, 0.05]))


def test_simulator_seeded_reproducibility() -> None:
    cfg1 = SimulatorConfig(seed=7, n_bonds=120, n_issuers=20, n_days=60)
    cfg2 = SimulatorConfig(seed=7, n_bonds=120, n_issuers=20, n_days=60)
    cfg3 = SimulatorConfig(seed=8, n_bonds=120, n_issuers=20, n_days=60)

    ds1 = simulate_market(cfg1)
    ds2 = simulate_market(cfg2)
    ds3 = simulate_market(cfg3)

    assert len(ds1.trades) == len(ds2.trades) > 0
    assert [t.clean_price for t in ds1.trades] == [t.clean_price for t in ds2.trades]
    assert [t.clean_price for t in ds1.trades] != [t.clean_price for t in ds3.trades]
