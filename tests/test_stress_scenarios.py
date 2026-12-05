"""Stress scenario tests: regime shift, unseen issuers, sparse, missing, bad prints, downgrade."""

from __future__ import annotations

from valuation.pipeline import run_single_seed


def test_stress_scenarios_robustness_and_aci_recovery() -> None:
    base_ov = {"n_bonds": 240, "n_issuers": 24, "n_days": 180}

    res_shift = run_single_seed(
        seed=301,
        config_overrides={
            **base_ov,
            "regime_shift_day": 152,
            "regime_shift_bps": 150.0,
            "noise_scale_bps": 16.0,
        },
    )
    rb = res_shift["regime_breakdown"]
    assert abs(rb["post_shift_aci_picp"] - 0.90) <= 0.05
    assert rb["post_shift_split_picp"] < 0.90
    assert rb["post_shift_aci_picp"] > rb["post_shift_split_picp"]

    res_unseen = run_single_seed(seed=302, config_overrides=base_ov, unseen_issuer_only=True)
    assert res_unseen["counts"]["n_test"] > 0
    assert res_unseen["methods"]["mondrian_cqr"]["spread_picp"] >= 0.75

    res_sparse = run_single_seed(
        seed=303,
        config_overrides={**base_ov, "trade_rate_scale": 0.15},
    )
    assert res_sparse["methods"]["mondrian_cqr"]["spread_picp"] >= 0.70

    res_missing = run_single_seed(seed=304, config_overrides=base_ov, mask_missing_frac=0.30)
    assert res_missing["methods"]["mondrian_cqr"]["spread_mae"] > 0.0
    assert res_missing["ood_flag_rate"] >= 0.0

    res_bad = run_single_seed(
        seed=305,
        config_overrides={**base_ov, "bad_print_rate": 0.05, "bad_print_shock_bps": 200.0},
    )
    assert res_bad["methods"]["mondrian_cqr"]["spread_picp"] >= 0.80

    res_dg = run_single_seed(
        seed=306,
        config_overrides={**base_ov, "downgrade_shock_day": 140, "downgrade_frac": 0.15},
    )
    assert res_dg["methods"]["cqr_aci"]["spread_picp"] >= 0.80
