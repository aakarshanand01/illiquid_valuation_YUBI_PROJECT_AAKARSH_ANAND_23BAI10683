"""End-to-end training, calibration, multi-seed evaluation, stress scenarios, and HTML report."""

from __future__ import annotations

import base64
import concurrent.futures
import ctypes
import io
import json
import os
import platform
import tempfile
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from jinja2 import Template
from matplotlib.figure import Figure
from numpy.typing import NDArray

from valuation.bond import Bond, CashFlow, generate_cash_flows
from valuation.comps import CompsBaseline
from valuation.conformal import (
    AdaptiveConformalInference,
    MondrianCQR,
    SplitCQR,
    mondrian_group_key,
)
from valuation.features import (
    ObservedTradeRecord,
    build_feature_table,
    enrich_trades_with_spreads,
)
from valuation.metrics import (
    grouped_coverage,
    interval_metrics,
    multi_quantile_pinball,
    regression_metrics,
    reliability_curve_metrics,
    summarize_across_seeds,
)
from valuation.models import QuantileSpreadModel
from valuation.ood import OODDetector
from valuation.pricing import _future_flows_and_times
from valuation.synthetic import SimulatorConfig, simulate_market
from valuation.valuer import _spread_to_price_interval

DEFAULT_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
QUANTILE_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RELIABILITY_LEVELS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


def collect_environment_info() -> dict[str, Any]:
    """Collect deterministic static hardware, OS, Python, and library versions."""
    ram_gb = 0.0
    if platform.system() == "Windows":
        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MemStatus()
        mem.dwLength = ctypes.sizeof(_MemStatus)
        windll = getattr(ctypes, "windll", None)
        if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            ram_gb = round(float(mem.ullTotalPhys) / (1024.0**3), 2)
    else:
        sysconf_names = getattr(os, "sysconf_names", {})
        sysconf_fn = getattr(os, "sysconf", None)
        if sysconf_fn is not None and "SC_PAGE_SIZE" in sysconf_names:
            pages = int(sysconf_fn("SC_PHYS_PAGES"))
            psize = int(sysconf_fn("SC_PAGE_SIZE"))
            ram_gb = round(float(pages * psize) / (1024.0**3), 2)

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_cores_logical": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
        },
    }


def _precompute_pricing_inputs(
    records: list[ObservedTradeRecord],
    flows_cache: dict[str, tuple[CashFlow, ...]],
) -> list[tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], float]]:
    """Precompute `(rf_yield, freq, face, amounts, times_years, accrued)` once per record."""
    out: list[tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], float]] = []
    for rec in records:
        flows = flows_cache[rec.bond.isin]
        amounts, times_years, acc = _future_flows_and_times(
            rec.bond, rec.trade.settlement_date, flows
        )
        out.append(
            (
                rec.rf_yield,
                float(int(rec.bond.frequency)),
                rec.bond.face_value,
                amounts,
                times_years,
                acc,
            )
        )
    return out


def _map_spread_intervals_to_prices(
    precomputed: list[tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], float]],
    s_lo: NDArray[np.float64],
    s_pt: NDArray[np.float64],
    s_hi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n = len(precomputed)
    p_lo = np.empty(n, dtype=np.float64)
    p_pt = np.empty(n, dtype=np.float64)
    p_hi = np.empty(n, dtype=np.float64)
    for i, (rf, m, face, amounts, times_years, acc) in enumerate(precomputed):
        if amounts.size == 0:
            p_lo[i] = face
            p_pt[i] = face
            p_hi[i] = face
            continue
        floor_y = -m + 1e-3
        y_lo = max(rf + float(s_lo[i]) / 1e4, floor_y)
        y_pt = max(rf + float(s_pt[i]) / 1e4, floor_y)
        y_hi = max(rf + float(s_hi[i]) / 1e4, floor_y)
        y_lo, y_pt, y_hi = sorted((y_lo, y_pt, y_hi))
        exp_t = -times_years * m
        lo_p = float(np.dot(amounts, np.power(1.0 + y_hi / m, exp_t)) - acc)
        pt_p = float(np.dot(amounts, np.power(1.0 + y_pt / m, exp_t)) - acc)
        hi_p = float(np.dot(amounts, np.power(1.0 + y_lo / m, exp_t)) - acc)
        lo_p, pt_p, hi_p = sorted((lo_p, pt_p, hi_p))
        p_lo[i] = lo_p
        p_pt[i] = pt_p
        p_hi[i] = hi_p
    return p_lo, p_pt, p_hi


def _maturity_bucket(ttm: float) -> str:
    if ttm < 3.0:
        return "<3Y"
    if ttm < 7.0:
        return "3-7Y"
    if ttm < 12.0:
        return "7-12Y"
    return ">=12Y"


def _evaluate_method_bundle(
    y_spread: NDArray[np.float64],
    y_price: NDArray[np.float64],
    precomputed: list[tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], float]],
    s_lo: NDArray[np.float64],
    s_pt: NDArray[np.float64],
    s_hi: NDArray[np.float64],
    alpha: float = 0.10,
) -> dict[str, float]:
    p_lo, p_pt, p_hi = _map_spread_intervals_to_prices(precomputed, s_lo, s_pt, s_hi)
    s_reg = regression_metrics(y_spread, s_pt)
    p_reg = regression_metrics(y_price, p_pt)
    s_int = interval_metrics(y_spread, s_lo, s_hi, alpha=alpha)
    p_int = interval_metrics(y_price, p_lo, p_hi, alpha=alpha)
    return {
        "spread_mae": s_reg["mae"],
        "spread_rmse": s_reg["rmse"],
        "spread_bias": s_reg["bias"],
        "spread_picp": s_int["picp"],
        "spread_mpiw": s_int["mpiw"],
        "spread_winkler": s_int["winkler"],
        "price_mae": p_reg["mae"],
        "price_rmse": p_reg["rmse"],
        "price_bias": p_reg["bias"],
        "price_picp": p_int["picp"],
        "price_mpiw": p_int["mpiw"],
        "price_winkler": p_int["winkler"],
    }


def run_single_seed(
    seed: int,
    config_overrides: dict[str, Any] | None = None,
    mask_missing_frac: float = 0.0,
    unseen_issuer_only: bool = False,
    collect_details: bool = False,
    also_missing_stress: bool = False,
) -> dict[str, Any]:
    """Run simulation, training, calibration, and evaluation for one deterministic seed."""
    cfg_kwargs: dict[str, Any] = {"seed": seed}
    if config_overrides:
        cfg_kwargs.update(config_overrides)
    cfg = SimulatorConfig(**cfg_kwargs)
    ds = simulate_market(cfg)
    assert ds.ground_truth is not None

    flows_cache: dict[str, tuple[CashFlow, ...]] = {
        isin: generate_cash_flows(b) for isin, b in ds.bonds.items()
    }
    records = enrich_trades_with_spreads(ds.trades, ds.bonds, ds.curves, flows_cache)
    df, y_spread, final_store = build_feature_table(records, lookback_days=45)

    rec_dates = np.array([r.trade.trade_date for r in records])
    y_price = np.array([r.trade.clean_price for r in records], dtype=np.float64)
    is_held_out = np.array([r.bond.issuer in ds.held_out_issuers for r in records], dtype=bool)

    tr_mask = rec_dates <= ds.train_end_date
    cal_mask = (rec_dates >= ds.cal_start_date) & (rec_dates <= ds.cal_end_date)
    te_mask = rec_dates >= ds.test_start_date

    if unseen_issuer_only:
        tr_mask = tr_mask & (~is_held_out)
        cal_mask = cal_mask & (~is_held_out)
        te_mask = te_mask & is_held_out

    x_tr, y_tr = df.loc[tr_mask], y_spread[tr_mask]
    x_cal, y_cal = df.loc[cal_mask], y_spread[cal_mask]
    x_te = df.loc[te_mask].copy() if mask_missing_frac > 0.0 else df.loc[te_mask]
    y_te = y_spread[te_mask]
    y_te_price = y_price[te_mask]

    cal_recs = [r for r, m in zip(records, cal_mask, strict=True) if m]
    te_recs = [r for r, m in zip(records, te_mask, strict=True) if m]
    precomputed_te = _precompute_pricing_inputs(te_recs, flows_cache)

    if mask_missing_frac > 0.0:
        rng_m = np.random.default_rng(seed + 9001)
        dyn_cols = [
            "last_bond_spread_bps",
            "ewma_bond_spread_bps",
            "peer_comp_spread_bps",
            "issuer_residual_bps",
            "staleness_days",
        ]
        for col in dyn_cols:
            drop = rng_m.random(len(x_te)) < mask_missing_frac
            x_te.loc[drop, col] = np.nan

    # 1. Baseline: Last-trade carry (+ peer fallback) + Gaussian residual std
    comps_fallback = CompsBaseline().fit(x_tr, y_tr)
    fb_tr = comps_fallback.predict_point(x_tr)
    fb_te = comps_fallback.predict_point(x_te)
    last_tr = x_tr["last_bond_spread_bps"].to_numpy(dtype=np.float64)
    last_te = x_te["last_bond_spread_bps"].to_numpy(dtype=np.float64)
    carry_tr = np.where(np.isnan(last_tr), fb_tr, last_tr)
    carry_te = np.where(np.isnan(last_te), fb_te, last_te)
    carry_std = float(max(10.0, np.std(y_tr - carry_tr)))
    z90 = 1.6448536269514722
    carry_metrics = _evaluate_method_bundle(
        y_te,
        y_te_price,
        precomputed_te,
        carry_te - z90 * carry_std,
        carry_te,
        carry_te + z90 * carry_std,
    )

    # 2. Baseline: Comps + Gaussian interval
    c_lo, c_pt, c_hi = comps_fallback.predict_interval(x_te, alpha=0.10)
    comps_metrics = _evaluate_method_bundle(
        y_te, y_te_price, precomputed_te, c_lo, c_pt, c_hi
    )

    # 3. Quantile LightGBM (uncalibrated)
    extra_qs = QUANTILE_GRID if collect_details else ()
    qmodel = QuantileSpreadModel(alpha=0.10, seed=seed, n_estimators=130).fit(
        x_tr, y_tr, fit_extra_quantiles=extra_qs
    )
    q_lo_cal, _, q_hi_cal = qmodel.predict_quantiles(x_cal)
    q_lo_te, pt_te, q_hi_te = qmodel.predict_quantiles(x_te)
    uncal_metrics = _evaluate_method_bundle(
        y_te, y_te_price, precomputed_te, q_lo_te, pt_te, q_hi_te
    )

    # 4. Split CQR
    split_cqr = SplitCQR().fit(y_cal, q_lo_cal, q_hi_cal)
    s_lo, s_pt, s_hi = split_cqr.predict(q_lo_te, pt_te, q_hi_te, alpha=0.10)
    split_metrics = _evaluate_method_bundle(
        y_te, y_te_price, precomputed_te, s_lo, s_pt, s_hi
    )

    # 5. Recency-weighted CQR
    weighted_cqr = SplitCQR().fit(
        y_cal,
        q_lo_cal,
        q_hi_cal,
        cal_dates=[r.trade.trade_date for r in cal_recs],
        decay_half_life_days=45.0,
    )
    w_lo, w_pt, w_hi = weighted_cqr.predict(q_lo_te, pt_te, q_hi_te, alpha=0.10)
    weighted_metrics = _evaluate_method_bundle(
        y_te, y_te_price, precomputed_te, w_lo, w_pt, w_hi
    )

    # 6. Mondrian CQR
    cal_groups = [mondrian_group_key(r.bond.rating, r.bond.amount_outstanding) for r in cal_recs]
    te_groups = [mondrian_group_key(r.bond.rating, r.bond.amount_outstanding) for r in te_recs]
    mcqr = MondrianCQR(min_group_size=30).fit(y_cal, q_lo_cal, q_hi_cal, cal_groups)
    m_lo, m_pt, m_hi = mcqr.predict(q_lo_te, pt_te, q_hi_te, te_groups, alpha=0.10)
    mondrian_metrics = _evaluate_method_bundle(
        y_te, y_te_price, precomputed_te, m_lo, m_pt, m_hi
    )

    # 7. CQR + ACI (online adaptation)
    aci = AdaptiveConformalInference(alpha=0.10, gamma=0.08, window_size=300).initialize(
        split_cqr.scores_
    )
    a_lo, a_pt, a_hi, _ = aci.run_online(y_te, q_lo_te, pt_te, q_hi_te)
    aci_metrics = _evaluate_method_bundle(
        y_te, y_te_price, precomputed_te, a_lo, a_pt, a_hi
    )

    # Multi-alpha PICP/MPIW/Winkler for Mondrian CQR
    alpha_sweep: dict[str, dict[str, float]] = {}
    for alpha_val in (0.20, 0.10, 0.05):
        al_lo, _, al_hi = mcqr.predict(q_lo_te, pt_te, q_hi_te, te_groups, alpha=alpha_val)
        key = f"alpha_{int(round((1.0 - alpha_val) * 100))}"
        alpha_sweep[key] = interval_metrics(y_te, al_lo, al_hi, alpha=alpha_val)

    # OOD flag rate
    ood = OODDetector().fit(x_tr, cal_widths_bps=(q_hi_cal - q_lo_cal))
    ood_flags, _, _ = ood.evaluate_batch(x_te, m_hi - m_lo)
    ood_flag_rate = float(np.mean([f == "LOW_CONFIDENCE" for f in ood_flags]))

    # Illiquid latent evaluation (stale non-trading bonds)
    illiquid_summary: dict[str, float] = {}
    if ds.illiquid_eval is not None and len(ds.illiquid_eval) > 0:
        ill_df = ds.illiquid_eval
        ill_rows: list[dict[str, float]] = []
        ill_groups: list[tuple[str, str]] = []
        ill_bonds: list[Bond] = []
        ill_settles: list[date] = []
        for row in ill_df.to_dict(orient="records"):
            b = ds.bonds[str(row["isin"])]
            as_of_d = row["as_of"]
            settle_d = row["settlement_date"]
            ill_rows.append(final_store.build_row(b, as_of_d, settle_date=settle_d))
            ill_groups.append(mondrian_group_key(b.rating, b.amount_outstanding))
            ill_bonds.append(b)
            ill_settles.append(settle_d)
        ill_feat = pd.DataFrame(ill_rows)
        iq_lo, ipt, iq_hi = qmodel.predict_quantiles(ill_feat)
        im_lo, im_pt, im_hi = mcqr.predict(iq_lo, ipt, iq_hi, ill_groups, alpha=0.10)
        lat_s = ill_df["latent_spread_bps"].to_numpy(dtype=np.float64)
        lat_p = ill_df["latent_clean_price"].to_numpy(dtype=np.float64)
        rf_ill = ill_df["rf_yield"].to_numpy(dtype=np.float64)
        p_lo_i = np.empty(len(ill_bonds), dtype=np.float64)
        p_pt_i = np.empty(len(ill_bonds), dtype=np.float64)
        p_hi_i = np.empty(len(ill_bonds), dtype=np.float64)
        for j, b in enumerate(ill_bonds):
            lo_j, pt_j, hi_j, _ = _spread_to_price_interval(
                b,
                ill_settles[j],
                float(rf_ill[j]),
                float(im_lo[j]),
                float(im_pt[j]),
                float(im_hi[j]),
                flows_cache[b.isin],
            )
            p_lo_i[j] = lo_j
            p_pt_i[j] = pt_j
            p_hi_i[j] = hi_j
        illiquid_summary = {
            "count": float(len(ill_bonds)),
            "spread_mae_vs_latent": float(np.mean(np.abs(im_pt - lat_s))),
            "spread_rmse_vs_latent": float(np.sqrt(np.mean((im_pt - lat_s) ** 2))),
            "price_mae_vs_latent": float(np.mean(np.abs(p_pt_i - lat_p))),
            "price_rmse_vs_latent": float(np.sqrt(np.mean((p_pt_i - lat_p) ** 2))),
            "latent_price_picp_90": float(np.mean((lat_p >= p_lo_i) & (lat_p <= p_hi_i))),
        }

    result: dict[str, Any] = {
        "seed": seed,
        "counts": {
            "n_bonds": len(ds.bonds),
            "n_trades_total": len(records),
            "n_train": int(np.sum(tr_mask)),
            "n_cal": int(np.sum(cal_mask)),
            "n_test": int(np.sum(te_mask)),
        },
        "split_dates": {
            "train_end": ds.train_end_date.isoformat(),
            "cal_start": ds.cal_start_date.isoformat(),
            "cal_end": ds.cal_end_date.isoformat(),
            "test_start": ds.test_start_date.isoformat(),
        },
        "methods": {
            "last_trade_carry": carry_metrics,
            "comps_gaussian": comps_metrics,
            "lgb_uncalibrated": uncal_metrics,
            "split_cqr": split_metrics,
            "weighted_cqr": weighted_metrics,
            "mondrian_cqr": mondrian_metrics,
            "cqr_aci": aci_metrics,
        },
        "alpha_sweep": alpha_sweep,
        "ood_flag_rate": ood_flag_rate,
        "mondrian_fallback_groups": sorted([f"{g[0]}|{g[1]}" for g in mcqr.fallback_groups_]),
        "illiquid_latent_eval": illiquid_summary,
    }

    # Extra regime breakdown if regime shift active
    if cfg.regime_shift_day is not None:
        shift_d = ds.business_days[cfg.regime_shift_day]
        te_dates = rec_dates[te_mask]
        post_m = te_dates >= shift_d
        pre_m = ~post_m
        result["regime_breakdown"] = {
            "pre_shift_split_picp": float(
                np.mean((y_te[pre_m] >= s_lo[pre_m]) & (y_te[pre_m] <= s_hi[pre_m]))
            ),
            "post_shift_split_picp": float(
                np.mean((y_te[post_m] >= s_lo[post_m]) & (y_te[post_m] <= s_hi[post_m]))
            ),
            "pre_shift_aci_picp": float(
                np.mean((y_te[pre_m] >= a_lo[pre_m]) & (y_te[pre_m] <= a_hi[pre_m]))
            ),
            "post_shift_aci_picp": float(
                np.mean((y_te[post_m] >= a_lo[post_m]) & (y_te[post_m] <= a_hi[post_m]))
            ),
        }

    if collect_details:
        # Reliability curve across nominal levels using Split CQR over base quantiles
        emp_covs: list[float] = []
        for nom in RELIABILITY_LEVELS:
            a_nom = 1.0 - nom
            r_lo, _, r_hi = mcqr.predict(q_lo_te, pt_te, q_hi_te, te_groups, alpha=a_nom)
            emp_covs.append(float(np.mean((y_te >= r_lo) & (y_te <= r_hi))))
        rel_curve = reliability_curve_metrics(RELIABILITY_LEVELS, emp_covs)

        q_grid_preds = qmodel.predict_quantile_grid(x_te, QUANTILE_GRID)
        pinball = multi_quantile_pinball(y_te, q_grid_preds, QUANTILE_GRID)

        by_rating = grouped_coverage(
            y_te, m_lo, m_hi, [r.bond.rating for r in te_recs], alpha=0.10
        )
        by_liquidity = grouped_coverage(
            y_te, m_lo, m_hi, [g[1] for g in te_groups], alpha=0.10
        )
        by_maturity = grouped_coverage(
            y_te, m_lo, m_hi, [_maturity_bucket(r.ttm_years) for r in te_recs], alpha=0.10
        )

        p_lo_m, p_pt_m, p_hi_m = _map_spread_intervals_to_prices(
            precomputed_te, m_lo, m_pt, m_hi
        )
        gt_te = ds.ground_truth.loc[te_mask].reset_index(drop=True)
        pred_df = pd.DataFrame(
            {
                "trade_id": [r.trade.trade_id for r in te_recs],
                "isin": [r.bond.isin for r in te_recs],
                "rating": [r.bond.rating for r in te_recs],
                "liquidity": [g[1] for g in te_groups],
                "trade_date": [r.trade.trade_date.isoformat() for r in te_recs],
                "staleness_days": x_te["staleness_days"].to_numpy(dtype=np.float64),
                "price": p_pt_m,
                "price_lo": p_lo_m,
                "price_hi": p_hi_m,
                "yield_spread_bps": m_pt,
                "spread_lo_bps": m_lo,
                "spread_hi_bps": m_hi,
                "obs_spread_bps": y_te,
                "obs_clean_price": y_te_price,
                "latent_spread_bps": gt_te["latent_spread_bps"].to_numpy(dtype=np.float64),
                "latent_clean_price": gt_te["latent_clean_price"].to_numpy(dtype=np.float64),
                "confidence_flag": ood_flags,
            }
        )
        result["details"] = {
            "reliability_curve": rel_curve,
            "pinball_losses": pinball,
            "coverage_by_rating": by_rating,
            "coverage_by_liquidity": by_liquidity,
            "coverage_by_maturity": by_maturity,
            "predictions_df": pred_df,
        }

    if also_missing_stress:
        rng_ms = np.random.default_rng(seed + 9001)
        x_miss = x_te.copy()
        for col in (
            "last_bond_spread_bps",
            "ewma_bond_spread_bps",
            "peer_comp_spread_bps",
            "issuer_residual_bps",
            "staleness_days",
        ):
            drop = rng_ms.random(len(x_miss)) < 0.30
            x_miss.loc[drop, col] = np.nan
        mq_lo, mpt, mq_hi = qmodel.predict_quantiles(x_miss)
        ms_lo, ms_pt, ms_hi = split_cqr.predict(mq_lo, mpt, mq_hi, alpha=0.10)
        mm_lo, mm_pt, mm_hi = mcqr.predict(mq_lo, mpt, mq_hi, te_groups, alpha=0.10)
        aci_ms = AdaptiveConformalInference(alpha=0.10, gamma=0.08, window_size=300).initialize(
            split_cqr.scores_
        )
        ma_lo, ma_pt, ma_hi, _ = aci_ms.run_online(y_te, mq_lo, mpt, mq_hi)
        result["missing_features_stress"] = {
            "seed": seed,
            "counts": result["counts"],
            "methods": {
                "split_cqr": _evaluate_method_bundle(
                    y_te, y_te_price, precomputed_te, ms_lo, ms_pt, ms_hi
                ),
                "mondrian_cqr": _evaluate_method_bundle(
                    y_te, y_te_price, precomputed_te, mm_lo, mm_pt, mm_hi
                ),
                "cqr_aci": _evaluate_method_bundle(
                    y_te, y_te_price, precomputed_te, ma_lo, ma_pt, ma_hi
                ),
            },
        }

        # Also evaluate unseen_issuers on the exact same simulated universe (no re-sim needed)
        tr_u = (rec_dates <= ds.train_end_date) & (~is_held_out)
        cal_u = (rec_dates >= ds.cal_start_date) & (rec_dates <= ds.cal_end_date) & (~is_held_out)
        te_u = (rec_dates >= ds.test_start_date) & is_held_out
        q_u = QuantileSpreadModel(alpha=0.10, seed=seed + 1000, n_estimators=130).fit(
            df.loc[tr_u], y_spread[tr_u]
        )
        u_cal_lo, _, u_cal_hi = q_u.predict_quantiles(df.loc[cal_u])
        u_te_lo, u_te_pt, u_te_hi = q_u.predict_quantiles(df.loc[te_u])
        cal_u_recs = [r for r, m in zip(records, cal_u, strict=True) if m]
        te_u_recs = [r for r, m in zip(records, te_u, strict=True) if m]
        pre_u = _precompute_pricing_inputs(te_u_recs, flows_cache)
        u_split = SplitCQR().fit(y_spread[cal_u], u_cal_lo, u_cal_hi)
        us_lo, us_pt, us_hi = u_split.predict(u_te_lo, u_te_pt, u_te_hi, alpha=0.10)
        u_cal_g = [mondrian_group_key(r.bond.rating, r.bond.amount_outstanding) for r in cal_u_recs]
        u_te_g = [mondrian_group_key(r.bond.rating, r.bond.amount_outstanding) for r in te_u_recs]
        u_mcqr = MondrianCQR(min_group_size=30).fit(
            y_spread[cal_u], u_cal_lo, u_cal_hi, u_cal_g
        )
        um_lo, um_pt, um_hi = u_mcqr.predict(u_te_lo, u_te_pt, u_te_hi, u_te_g, alpha=0.10)
        u_aci = AdaptiveConformalInference(alpha=0.10, gamma=0.08, window_size=300).initialize(
            u_split.scores_
        )
        ua_lo, ua_pt, ua_hi, _ = u_aci.run_online(y_spread[te_u], u_te_lo, u_te_pt, u_te_hi)
        y_u = y_spread[te_u]
        y_up = y_price[te_u]
        result["unseen_issuers_stress"] = {
            "seed": seed,
            "counts": {
                "n_train": int(np.sum(tr_u)),
                "n_cal": int(np.sum(cal_u)),
                "n_test": int(np.sum(te_u)),
            },
            "methods": {
                "split_cqr": _evaluate_method_bundle(y_u, y_up, pre_u, us_lo, us_pt, us_hi),
                "mondrian_cqr": _evaluate_method_bundle(y_u, y_up, pre_u, um_lo, um_pt, um_hi),
                "cqr_aci": _evaluate_method_bundle(y_u, y_up, pre_u, ua_lo, ua_pt, ua_hi),
            },
        }

    return result


def _seed_worker(
    args: tuple[int, bool, dict[str, Any] | None, bool],
) -> dict[str, Any]:
    seed, collect, overrides, missing_stress = args
    return run_single_seed(
        seed=seed,
        config_overrides=overrides,
        collect_details=collect,
        also_missing_stress=missing_stress,
    )


def _stress_worker(
    spec: tuple[str, int, dict[str, Any], float, bool],
) -> tuple[str, dict[str, Any]]:
    name, seed, overrides, mask_frac, unseen = spec
    res = run_single_seed(
        seed=seed,
        config_overrides=overrides,
        mask_missing_frac=mask_frac,
        unseen_issuer_only=unseen,
        collect_details=False,
    )
    return name, res


def _fig_to_base64(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_report_html(metrics: dict[str, Any], pred_df: pd.DataFrame, out_path: Path) -> None:
    # 1. Reliability diagram
    rel = metrics["reliability_curve"]
    fig1, ax1 = plt.subplots(figsize=(5.5, 4.0))
    nom = rel["nominal"]
    emp = rel["empirical"]
    ax1.plot([0.45, 0.98], [0.45, 0.98], "--", color="#64748b", label="Ideal y = x")
    ax1.plot(nom, emp, "o-", color="#2563eb", linewidth=2.2, label="Mondrian CQR")
    ax1.set_xlabel("Nominal Coverage (1 - alpha)")
    ax1.set_ylabel("Empirical Coverage (PICP)")
    ax1.set_title(f"Reliability Diagram (ECE={rel['ece_coverage_error']:.4f})")
    ax1.legend()
    ax1.grid(alpha=0.25)
    img_reliability = _fig_to_base64(fig1)

    # 2. Coverage by Rating & Liquidity
    fig2, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    rat_cov = metrics["coverage_by_rating"]
    r_keys = [r for r in ("AAA", "AA", "A", "BBB", "BB", "B") if r in rat_cov]
    axes[0].bar(r_keys, [rat_cov[k]["picp"] for k in r_keys], color="#0ea5e9")
    axes[0].axhline(0.90, color="#ef4444", linestyle="--", linewidth=1.2)
    axes[0].set_ylim(0.75, 1.0)
    axes[0].set_title("90% Coverage by Rating")
    axes[0].set_ylabel("PICP")
    axes[0].grid(axis="y", alpha=0.25)

    liq_cov = metrics["coverage_by_liquidity"]
    l_keys = [k for k in ("LIQUID", "MEDIUM", "ILLIQUID") if k in liq_cov]
    axes[1].bar(l_keys, [liq_cov[k]["picp"] for k in l_keys], color="#10b981")
    axes[1].axhline(0.90, color="#ef4444", linestyle="--", linewidth=1.2)
    axes[1].set_ylim(0.75, 1.0)
    axes[1].set_title("90% Coverage by Liquidity Bucket")
    axes[1].grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    img_buckets = _fig_to_base64(fig2)

    # 3. Interval width vs staleness scatter
    fig3, ax3 = plt.subplots(figsize=(6.5, 4.0))
    sub = pred_df.dropna(subset=["staleness_days"]).head(1500)
    widths = sub["spread_hi_bps"] - sub["spread_lo_bps"]
    ax3.scatter(sub["staleness_days"], widths, alpha=0.35, s=14, color="#6366f1")
    ax3.set_xlabel("Days Since Last Trade (Staleness)")
    ax3.set_ylabel("Calibrated 90% Spread Width (bps)")
    ax3.set_title("Interval Width vs. Bond Staleness")
    ax3.grid(alpha=0.25)
    img_scatter = _fig_to_base64(fig3)

    # 4. Baseline MAE & PICP comparison
    fig4, ax4 = plt.subplots(figsize=(6.5, 4.0))
    m_order = [
        "last_trade_carry",
        "comps_gaussian",
        "lgb_uncalibrated",
        "split_cqr",
        "mondrian_cqr",
        "cqr_aci",
    ]
    labels = ["Carry", "Comps+Gauss", "LGB Raw", "Split CQR", "Mondrian CQR", "CQR+ACI"]
    picps = [metrics["baselines"][m]["spread_picp"]["mean"] for m in m_order]
    colors = ["#94a3b8", "#64748b", "#f59e0b", "#3b82f6", "#10b981", "#8b5cf6"]
    ax4.bar(labels, picps, color=colors)
    ax4.axhline(0.90, color="#ef4444", linestyle="--", linewidth=1.4, label="Target 90%")
    ax4.set_ylim(0.55, 1.0)
    ax4.set_ylabel("Empirical Coverage (PICP)")
    ax4.set_title("Baseline Coverage Comparison (10-Seed Mean)")
    ax4.tick_params(axis="x", rotation=20)
    ax4.legend()
    ax4.grid(axis="y", alpha=0.25)
    img_baselines = _fig_to_base64(fig4)

    tmpl = Template(
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Illiquid Asset Valuation & Uncertainty Calibration Report</title>
<style>
  :root {
    --bg: #ffffff; --fg: #0f172a; --muted: #475569;
    --card: #f8fafc; --border: #cbd5e1; --accent: #2563eb;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f172a; --fg: #f1f5f9; --muted: #94a3b8;
      --card: #1e293b; --border: #334155; --accent: #60a5fa;
    }
  }
  body {
    font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--fg);
    margin: 24px auto; max-width: 1140px; padding: 0 16px; line-height: 1.5;
  }
  h1, h2 { border-bottom: 1px solid var(--border); padding-bottom: 6px; }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px; margin: 16px 0 24px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 14px;
  }
  .kpi-label {
    font-size: 12px; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.04em;
  }
  .kpi-val { font-size: 22px; font-weight: 700; color: var(--accent); margin-top: 4px; }
  .grid2 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px; margin: 16px 0;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px;
  }
  img { max-width: 100%; height: auto; border-radius: 4px; background: #ffffff; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0 24px; font-size: 13px; }
  th, td { border: 1px solid var(--border); padding: 7px 9px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { background: var(--card); }
</style>
</head>
<body>
<h1>Illiquid Fixed-Income Valuation &amp; Uncertainty Calibration</h1>
<p>Aggregated across {{ n_seeds }} independent seeds
({{ env.cpu_cores_logical }} logical cores, {{ env.os }}, Python {{ env.python_version }}).</p>

<div class="kpis">
  <div class="kpi"><div class="kpi-label">Mondrian Spread MAE</div>
    <div class="kpi-val">{{ "%.2f"|format(m.spread_mae.mean) }} bps</div></div>
  <div class="kpi"><div class="kpi-label">Mondrian Price MAE</div>
    <div class="kpi-val">{{ "%.3f"|format(m.price_mae.mean) }} pts</div></div>
  <div class="kpi"><div class="kpi-label">90% PICP (Target 0.90)</div>
    <div class="kpi-val">{{ "%.3f"|format(m.spread_picp.mean) }}</div></div>
  <div class="kpi"><div class="kpi-label">90% MPIW (Sharpness)</div>
    <div class="kpi-val">{{ "%.1f"|format(m.spread_mpiw.mean) }} bps</div></div>
  <div class="kpi"><div class="kpi-label">Winkler Score (90%)</div>
    <div class="kpi-val">{{ "%.1f"|format(m.spread_winkler.mean) }}</div></div>
  <div class="kpi"><div class="kpi-label">OOD Flag Rate</div>
    <div class="kpi-val">{{ "%.1f"|format(ood_rate * 100) }}%</div></div>
</div>

<div class="grid2">
  <div class="card">
    <img src="data:image/png;base64,{{ img_reliability }}" alt="Reliability Diagram" />
  </div>
  <div class="card">
    <img src="data:image/png;base64,{{ img_baselines }}" alt="Baselines" />
  </div>
  <div class="card">
    <img src="data:image/png;base64,{{ img_buckets }}" alt="Coverage by Bucket" />
  </div>
  <div class="card">
    <img src="data:image/png;base64,{{ img_scatter }}" alt="Width vs Staleness" />
  </div>
</div>

<h2>Baseline Comparison (10-Seed Mean &plusmn; 95% CI)</h2>
<table>
  <thead><tr>
    <th>Method</th><th>Spread MAE (bps)</th><th>Price MAE (pts)</th>
    <th>90% PICP</th><th>90% MPIW (bps)</th><th>Winkler Score</th>
  </tr></thead>
  <tbody>
  {% for name, row in baselines.items() %}
    <tr>
      <td>{{ name }}</td>
      <td>{{ "%.2f"|format(row.spread_mae.mean) }}
          &plusmn; {{ "%.2f"|format(row.spread_mae.ci95_half) }}</td>
      <td>{{ "%.3f"|format(row.price_mae.mean) }}
          &plusmn; {{ "%.3f"|format(row.price_mae.ci95_half) }}</td>
      <td>{{ "%.3f"|format(row.spread_picp.mean) }}
          &plusmn; {{ "%.3f"|format(row.spread_picp.ci95_half) }}</td>
      <td>{{ "%.1f"|format(row.spread_mpiw.mean) }}</td>
      <td>{{ "%.1f"|format(row.spread_winkler.mean) }}</td>
    </tr>
  {% endfor %}
  </tbody>
</table>

<h2>Stress Scenarios (Single-Seed Diagnostics)</h2>
<table>
  <thead><tr>
    <th>Scenario</th><th>Mondrian MAE (bps)</th><th>Split CQR PICP</th>
    <th>Mondrian PICP</th><th>CQR+ACI PICP</th><th>Winkler (CQR+ACI)</th>
  </tr></thead>
  <tbody>
  {% for sname, sc in stress.items() %}
    <tr>
      <td>{{ sname }}</td>
      <td>{{ "%.2f"|format(sc.methods.mondrian_cqr.spread_mae) }}</td>
      <td>{{ "%.3f"|format(sc.methods.split_cqr.spread_picp) }}</td>
      <td>{{ "%.3f"|format(sc.methods.mondrian_cqr.spread_picp) }}</td>
      <td>{{ "%.3f"|format(sc.methods.cqr_aci.spread_picp) }}</td>
      <td>{{ "%.1f"|format(sc.methods.cqr_aci.spread_winkler) }}</td>
    </tr>
  {% endfor %}
  </tbody>
</table>
</body>
</html>"""
    )
    html = tmpl.render(
        n_seeds=len(metrics["seeds"]),
        env=metrics["environment"],
        m=metrics["baselines"]["mondrian_cqr"],
        ood_rate=metrics["ood_flag_rate"]["mean"],
        baselines=metrics["baselines"],
        stress=metrics["stress_scenarios"],
        img_reliability=img_reliability,
        img_buckets=img_buckets,
        img_scatter=img_scatter,
        img_baselines=img_baselines,
    )
    out_path.write_text(html, encoding="utf-8")


def run_full_pipeline(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    out_dir: Path = Path("artifacts"),
    max_workers: int | None = None,
    include_stress: bool = True,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run multi-seed evaluation, baseline ablations, and stress scenarios deterministically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max_workers if max_workers is not None else min(4, os.cpu_count() or 1)

    seed_tasks = [
        (s, i == 0, config_overrides, (i == 0 and include_stress))
        for i, s in enumerate(seeds)
    ]
    stress_specs: list[tuple[str, int, dict[str, Any], float, bool]] = [
        (
            "regime_shift_150bps",
            201,
            {"regime_shift_day": 640, "regime_shift_bps": 150.0},
            0.0,
            False,
        ),
        ("sparse_data_10pct", 203, {"trade_rate_scale": 0.10}, 0.0, False),
        (
            "bad_prints_5pct",
            205,
            {"bad_print_rate": 0.05, "bad_print_shock_bps": 200.0},
            0.0,
            False,
        ),
        (
            "rating_downgrade_shock",
            206,
            {"downgrade_shock_day": 640, "downgrade_frac": 0.15},
            0.0,
            False,
        ),
    ]

    stress_results: dict[str, Any] = {}
    if workers <= 1 or (len(seeds) == 1 and not include_stress):
        seed_results = [_seed_worker(t) for t in seed_tasks]
        if include_stress:
            for k, v in [_stress_worker(sp) for sp in stress_specs]:
                stress_results[k] = v
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            seed_futs = [pool.submit(_seed_worker, t) for t in seed_tasks]
            stress_futs = (
                [pool.submit(_stress_worker, sp) for sp in stress_specs] if include_stress else []
            )
            seed_results = [f.result() for f in seed_futs]
            for f in stress_futs:
                k, v = f.result()
                stress_results[k] = v
    if include_stress and "missing_features_stress" in seed_results[0]:
        stress_results["missing_features_30pct"] = seed_results[0]["missing_features_stress"]
    if include_stress and "unseen_issuers_stress" in seed_results[0]:
        stress_results["unseen_issuers"] = seed_results[0]["unseen_issuers_stress"]

    # Aggregate 10-seed metrics with 95% CIs
    method_names = list(seed_results[0]["methods"].keys())
    metric_keys = list(seed_results[0]["methods"][method_names[0]].keys())
    baselines_summary: dict[str, dict[str, dict[str, float]]] = {}
    for m_name in method_names:
        baselines_summary[m_name] = {}
        for k in metric_keys:
            vals = [float(r["methods"][m_name][k]) for r in seed_results]
            baselines_summary[m_name][k] = summarize_across_seeds(vals)

    alpha_summary: dict[str, dict[str, dict[str, float]]] = {}
    for a_key in ("alpha_80", "alpha_90", "alpha_95"):
        alpha_summary[a_key] = {}
        for k in ("picp", "mpiw", "winkler", "nominal"):
            vals = [float(r["alpha_sweep"][a_key][k]) for r in seed_results]
            alpha_summary[a_key][k] = summarize_across_seeds(vals)

    carry_mae = baselines_summary["last_trade_carry"]["spread_mae"]["mean"]
    comps_mae = baselines_summary["comps_gaussian"]["spread_mae"]["mean"]
    mond_mae = baselines_summary["mondrian_cqr"]["spread_mae"]["mean"]
    improvements = {
        "mae_reduction_vs_carry_pct": float(100.0 * (carry_mae - mond_mae) / max(carry_mae, 1e-9)),
        "mae_reduction_vs_comps_pct": float(100.0 * (comps_mae - mond_mae) / max(comps_mae, 1e-9)),
    }

    ill_keys = list(seed_results[0]["illiquid_latent_eval"].keys())
    ill_summary = {
        k: summarize_across_seeds([float(r["illiquid_latent_eval"][k]) for r in seed_results])
        for k in ill_keys
    }

    primary_details = seed_results[0]["details"]
    pred_df: pd.DataFrame = primary_details["predictions_df"]
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    metrics_payload: dict[str, Any] = {
        "config": asdict(SimulatorConfig(seed=seeds[0])),
        "seeds": list(seeds),
        "environment": collect_environment_info(),
        "dataset_summary": seed_results[0]["counts"],
        "split_dates": seed_results[0]["split_dates"],
        "baselines": baselines_summary,
        "improvements": improvements,
        "alpha_sweep": alpha_summary,
        "ood_flag_rate": summarize_across_seeds([float(r["ood_flag_rate"]) for r in seed_results]),
        "mondrian_fallback_groups_seed0": seed_results[0]["mondrian_fallback_groups"],
        "illiquid_latent_eval": ill_summary,
        "reliability_curve": primary_details["reliability_curve"],
        "pinball_losses": primary_details["pinball_losses"],
        "coverage_by_rating": primary_details["coverage_by_rating"],
        "coverage_by_liquidity": primary_details["coverage_by_liquidity"],
        "coverage_by_maturity": primary_details["coverage_by_maturity"],
        "stress_scenarios": stress_results,
    }
    # Convert date objects inside config to ISO string cleanly
    metrics_payload["config"]["start_date"] = SimulatorConfig().start_date.isoformat()

    metrics_json = json.dumps(metrics_payload, sort_keys=True, indent=2)
    (out_dir / "metrics.json").write_text(metrics_json, encoding="utf-8", newline="\n")
    _render_report_html(metrics_payload, pred_df, out_dir / "report.html")
    return metrics_payload
