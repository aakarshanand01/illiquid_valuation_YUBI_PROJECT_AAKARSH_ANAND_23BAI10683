"""Public Valuer API mapping calibrated spread intervals monotonically to clean prices."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from valuation.bond import Bond, CashFlow, generate_cash_flows
from valuation.conformal import (
    AdaptiveConformalInference,
    MondrianCQR,
    SplitCQR,
    mondrian_group_key,
)
from valuation.conventions import DayCount, settlement_date, year_fraction
from valuation.curve import YieldCurve
from valuation.features import (
    FEATURE_COLUMNS,
    ObservedTradeRecord,
    PointInTimeFeatureStore,
    build_feature_table,
    enrich_trades_with_spreads,
)
from valuation.models import QuantileSpreadModel
from valuation.ood import OODDetector
from valuation.pricing import (
    clean_price_from_yield,
    convexity,
    dv01,
    modified_duration,
)
from valuation.synthetic import RATING_BASE_SPREAD_BPS, RATING_TO_IDX, Trade


@dataclass(frozen=True)
class Valuation:
    """Calibrated point and interval valuation for a fixed-income instrument."""

    isin: str
    as_of: date
    settlement_date: date
    price: float
    price_lo: float
    price_hi: float
    yield_spread_bps: float
    spread_lo_bps: float
    spread_hi_bps: float
    ytm: float
    rf_yield: float
    modified_duration: float
    convexity: float
    dv01: float
    alpha: float
    confidence_flag: Literal["OK", "LOW_CONFIDENCE"]
    explanation: str


def _latest_curve(curves: dict[date, YieldCurve], as_of: date) -> YieldCurve:
    if as_of in curves:
        return curves[as_of]
    dates = sorted(curves.keys())
    idx = int(np.searchsorted(dates, as_of, side="right")) - 1
    return curves[dates[max(0, idx)]]


def _spread_to_price_interval(
    bond: Bond,
    settle_d: date,
    rf_yield: float,
    s_lo_bps: float,
    s_pt_bps: float,
    s_hi_bps: float,
    flows: tuple[CashFlow, ...],
) -> tuple[float, float, float, float]:
    """Map `(s_lo, s_pt, s_hi)` monotonically to `(price_lo, price, price_hi, ytm_pt)`.

    Since bond price is strictly decreasing in yield:
        P_lo = Price(rf + s_hi / 1e4),  P_hi = Price(rf + s_lo / 1e4).
    """
    m = float(int(bond.frequency))
    floor_y = -m + 1e-3
    y_lo = max(rf_yield + s_lo_bps / 1e4, floor_y)
    y_pt = max(rf_yield + s_pt_bps / 1e4, floor_y)
    y_hi = max(rf_yield + s_hi_bps / 1e4, floor_y)

    # Ensure yield ordering before inverse price mapping
    y_lo, y_pt, y_hi = sorted((y_lo, y_pt, y_hi))

    p_lo = clean_price_from_yield(bond, y_hi, settle_d, flows)
    p_pt = clean_price_from_yield(bond, y_pt, settle_d, flows)
    p_hi = clean_price_from_yield(bond, y_lo, settle_d, flows)
    p_lo, p_pt, p_hi = sorted((p_lo, p_pt, p_hi))
    return float(p_lo), float(p_pt), float(p_hi), float(y_pt)


def _format_explanation(
    bond: Bond,
    row: dict[str, float],
    s_pt: float,
    s_lo: float,
    s_hi: float,
    flag: str,
    reasons: tuple[str, ...],
    used_fallback: bool,
) -> str:
    peer = row.get("peer_comp_spread_bps", float("nan"))
    stale = row.get("staleness_days", float("nan"))
    iss_res = row.get("issuer_residual_bps", float("nan"))
    mkt = row.get("market_spread_factor_bps", 0.0)
    stale_str = "no_prior_trade" if np.isnan(stale) else f"{stale:.0f}d"
    peer_str = "n/a" if np.isnan(peer) else f"{peer:.1f}bps"
    iss_str = "n/a" if np.isnan(iss_res) else f"{iss_res:+.1f}bps"
    grp_note = " (pooled fallback)" if used_fallback else ""
    base = (
        f"spread={s_pt:.1f}bps [{s_lo:.1f}, {s_hi:.1f}]; "
        f"peer={peer_str}, staleness={stale_str}, issuer_res={iss_str}, "
        f"mkt={mkt:+.1f}bps, rating={bond.rating}{grp_note}"
    )
    if flag != "OK" and reasons:
        return f"{base}; FLAGS={','.join(reasons)}"
    return base


@dataclass
class Valuer:
    """End-to-end illiquid bond valuation and conformal uncertainty engine."""

    alpha: float = 0.10
    seed: int = 42
    calibration_mode: Literal["split", "mondrian", "weighted"] = "mondrian"
    lookback_days: int = 45
    n_estimators: int = 200
    min_group_size: int = 30
    decay_half_life_days: float = 45.0

    model_: QuantileSpreadModel = field(init=False)
    split_cqr_: SplitCQR = field(default_factory=SplitCQR)
    weighted_cqr_: SplitCQR = field(default_factory=SplitCQR)
    mondrian_cqr_: MondrianCQR = field(init=False)
    aci_: AdaptiveConformalInference = field(init=False)
    ood_: OODDetector = field(default_factory=OODDetector)
    feature_store_: PointInTimeFeatureStore = field(init=False)
    _causal_store_cache: dict[date, PointInTimeFeatureStore] = field(default_factory=dict)
    curves_: dict[date, YieldCurve] = field(default_factory=dict)
    records_: list[ObservedTradeRecord] = field(default_factory=list)
    flows_cache_: dict[str, tuple[CashFlow, ...]] = field(default_factory=dict)
    is_fitted_: bool = False

    def __post_init__(self) -> None:
        self.model_ = QuantileSpreadModel(
            alpha=self.alpha, seed=self.seed, n_estimators=self.n_estimators
        )
        self.mondrian_cqr_ = MondrianCQR(min_group_size=self.min_group_size)
        self.aci_ = AdaptiveConformalInference(alpha=self.alpha)
        self.feature_store_ = PointInTimeFeatureStore(lookback_days=self.lookback_days)

    def fit(
        self,
        trades: list[Trade],
        bonds: dict[str, Bond],
        curves: dict[date, YieldCurve],
        train_end_date: date | None = None,
        cal_start_date: date | None = None,
        cal_end_date: date | None = None,
        fit_extra_quantiles: tuple[float, ...] = (),
    ) -> Valuer:
        """Fit spread quantile model, conformal calibrators, and OOD guard chronologically."""
        self.curves_ = curves
        self.flows_cache_ = {isin: generate_cash_flows(b) for isin, b in bonds.items()}
        records = enrich_trades_with_spreads(trades, bonds, curves, self.flows_cache_)
        self.records_ = records

        if len(records) == 0:
            self.feature_store_ = PointInTimeFeatureStore(lookback_days=self.lookback_days)
            self.is_fitted_ = True
            return self

        df, targets, store = build_feature_table(records, lookback_days=self.lookback_days)
        self.feature_store_ = store
        self._causal_store_cache.clear()
        rec_dates = np.array([r.trade.trade_date for r in records])

        if train_end_date is not None and cal_start_date is not None and cal_end_date is not None:
            tr_mask = rec_dates <= train_end_date
            cal_mask = (rec_dates >= cal_start_date) & (rec_dates <= cal_end_date)
        else:
            n = len(records)
            tr_end = max(1, int(0.70 * n))
            cal_start = tr_end if n < 40 else min(n - 1, int(0.75 * n))
            tr_mask = np.zeros(n, dtype=bool)
            tr_mask[:tr_end] = True
            cal_mask = np.zeros(n, dtype=bool)
            cal_mask[cal_start:] = True

        if not np.any(tr_mask):
            tr_mask[:] = True
        if not np.any(cal_mask):
            cal_mask = tr_mask.copy()

        x_tr, y_tr = df.loc[tr_mask], targets[tr_mask]
        x_cal, y_cal = df.loc[cal_mask], targets[cal_mask]
        cal_recs = [r for r, m in zip(records, cal_mask, strict=True) if m]

        self.model_.fit(x_tr, y_tr, fit_extra_quantiles=fit_extra_quantiles)
        q_lo_cal, pt_cal, q_hi_cal = self.model_.predict_quantiles(x_cal)

        self.split_cqr_.fit(y_cal, q_lo_cal, q_hi_cal)
        self.weighted_cqr_.fit(
            y_cal,
            q_lo_cal,
            q_hi_cal,
            cal_dates=[r.trade.trade_date for r in cal_recs],
            decay_half_life_days=self.decay_half_life_days,
        )
        cal_groups = [
            mondrian_group_key(r.bond.rating, r.bond.amount_outstanding) for r in cal_recs
        ]
        self.mondrian_cqr_.fit(y_cal, q_lo_cal, q_hi_cal, cal_groups)
        self.aci_.initialize(self.split_cqr_.scores_)

        cal_lo, _, cal_hi = self.mondrian_cqr_.predict(
            q_lo_cal, pt_cal, q_hi_cal, cal_groups, alpha=self.alpha
        )
        self.ood_.fit(x_tr, cal_widths_bps=(cal_hi - cal_lo))
        self.is_fitted_ = True
        return self

    def _causal_store_for_date(self, as_of: date) -> PointInTimeFeatureStore:
        """Return causal store containing only trades strictly `< as_of`."""
        if not self.records_ or as_of > self.records_[-1].trade.trade_date:
            return self.feature_store_
        cached = self._causal_store_cache.get(as_of)
        if cached is not None:
            return cached
        store = PointInTimeFeatureStore(lookback_days=self.lookback_days)
        for rec in self.records_:
            if rec.trade.trade_date >= as_of:
                break
            store.ingest_record(rec)
        if len(self._causal_store_cache) >= 32:
            self._causal_store_cache.clear()
        self._causal_store_cache[as_of] = store
        return store

    def _calibrate_spreads(
        self,
        q_lo: NDArray[np.float64],
        pt: NDArray[np.float64],
        q_hi: NDArray[np.float64],
        groups: list[tuple[str, str]],
        alpha: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], list[bool]]:
        if self.calibration_mode == "split":
            lo, p, hi = self.split_cqr_.predict(q_lo, pt, q_hi, alpha=alpha)
            return lo, p, hi, [False] * len(groups)
        if self.calibration_mode == "weighted":
            lo, p, hi = self.weighted_cqr_.predict(q_lo, pt, q_hi, alpha=alpha)
            return lo, p, hi, [False] * len(groups)
        lo, p, hi = self.mondrian_cqr_.predict(q_lo, pt, q_hi, groups, alpha=alpha)
        fallbacks = [
            self.mondrian_cqr_.correction_for_group(g, alpha)[1] for g in groups
        ]
        return lo, p, hi, fallbacks

    def value(
        self,
        bond: Bond,
        as_of: date,
        alpha: float | None = None,
        settle_days: int = 2,
        feature_overrides: dict[str, float] | None = None,
    ) -> Valuation:
        """Value a single bond as of `as_of`, returning price, calibrated interval, and OOD flag."""
        eff_alpha = self.alpha if alpha is None else float(alpha)
        settle_d = settlement_date(as_of, settle_days=settle_days, holiday_calendar=bond.calendar)
        flows = self.flows_cache_.get(bond.isin)
        if flows is None:
            flows = generate_cash_flows(bond)
            self.flows_cache_[bond.isin] = flows

        # Validates settle_d <= maturity_date; raises SettlementError if matured
        ttm = year_fraction(settle_d, bond.maturity_date, DayCount.ACT_365F)
        rf = 0.04 if not self.curves_ else _latest_curve(self.curves_, as_of).rate(ttm)

        if settle_d == bond.maturity_date:
            return Valuation(
                isin=bond.isin,
                as_of=as_of,
                settlement_date=settle_d,
                price=bond.face_value,
                price_lo=bond.face_value,
                price_hi=bond.face_value,
                yield_spread_bps=0.0,
                spread_lo_bps=0.0,
                spread_hi_bps=0.0,
                ytm=bond.coupon_rate,
                rf_yield=rf,
                modified_duration=0.0,
                convexity=0.0,
                dv01=0.0,
                alpha=eff_alpha,
                confidence_flag="OK",
                explanation="At maturity redemption at par.",
            )

        store = self._causal_store_for_date(as_of)
        row = store.build_row(bond, as_of, settle_date=settle_d)
        if feature_overrides:
            row.update(feature_overrides)
        feat_df = pd.DataFrame([row], columns=list(FEATURE_COLUMNS))

        if not self.records_ or not self.is_fitted_:
            r_idx = RATING_TO_IDX.get(bond.rating, 3)
            base_s = RATING_BASE_SPREAD_BPS[r_idx]
            s_lo, s_pt, s_hi = base_s - 60.0, base_s, base_s + 60.0
            flag: Literal["OK", "LOW_CONFIDENCE"] = "LOW_CONFIDENCE"
            reasons: tuple[str, ...] = ("unfitted_model",)
            used_fb = True
        else:
            q_lo, pt, q_hi = self.model_.predict_quantiles(feat_df)
            grp = [mondrian_group_key(bond.rating, bond.amount_outstanding)]
            s_lo_a, s_pt_a, s_hi_a, fb_list = self._calibrate_spreads(
                q_lo, pt, q_hi, grp, eff_alpha
            )
            s_lo = float(s_lo_a[0])
            s_pt = float(s_pt_a[0])
            s_hi = float(s_hi_a[0])
            used_fb = fb_list[0]
            flags, _, reasons_list = self.ood_.evaluate_batch(feat_df, s_hi_a - s_lo_a)
            flag = "LOW_CONFIDENCE" if flags[0] == "LOW_CONFIDENCE" else "OK"
            reasons = reasons_list[0]

        p_lo, p_pt, p_hi, y_pt = _spread_to_price_interval(
            bond, settle_d, rf, s_lo, s_pt, s_hi, flows
        )
        mod_dur = modified_duration(bond, y_pt, settle_d, flows)
        conv = convexity(bond, y_pt, settle_d, flows)
        dv = dv01(bond, y_pt, settle_d, flows)
        expl = _format_explanation(bond, row, s_pt, s_lo, s_hi, flag, reasons, used_fb)

        return Valuation(
            isin=bond.isin,
            as_of=as_of,
            settlement_date=settle_d,
            price=p_pt,
            price_lo=p_lo,
            price_hi=p_hi,
            yield_spread_bps=s_pt,
            spread_lo_bps=s_lo,
            spread_hi_bps=s_hi,
            ytm=y_pt,
            rf_yield=rf,
            modified_duration=mod_dur,
            convexity=conv,
            dv01=dv,
            alpha=eff_alpha,
            confidence_flag=flag,
            explanation=expl,
        )

    def value_feature_batch(
        self,
        bonds: list[Bond],
        as_of_dates: list[date],
        settle_dates: list[date],
        rf_yields: NDArray[np.float64],
        features_df: pd.DataFrame,
        alpha: float | None = None,
    ) -> list[Valuation]:
        """Fast batched valuation when causal features and benchmark yields are precomputed."""
        eff_alpha = self.alpha if alpha is None else float(alpha)
        q_lo, pt, q_hi = self.model_.predict_quantiles(features_df)
        groups = [mondrian_group_key(b.rating, b.amount_outstanding) for b in bonds]
        s_lo, s_pt, s_hi, fb_list = self._calibrate_spreads(q_lo, pt, q_hi, groups, eff_alpha)
        flags, _, reasons_list = self.ood_.evaluate_batch(features_df, s_hi - s_lo)

        records_dict = features_df.to_dict(orient="records")
        out: list[Valuation] = []
        for i, bond in enumerate(bonds):
            flows = self.flows_cache_.get(bond.isin)
            if flows is None:
                flows = generate_cash_flows(bond)
                self.flows_cache_[bond.isin] = flows
            settle_d = settle_dates[i]
            rf = float(rf_yields[i])
            p_lo, p_pt, p_hi, y_pt = _spread_to_price_interval(
                bond,
                settle_d,
                rf,
                float(s_lo[i]),
                float(s_pt[i]),
                float(s_hi[i]),
                flows,
            )
            mod_dur = modified_duration(bond, y_pt, settle_d, flows)
            conv = convexity(bond, y_pt, settle_d, flows)
            dv = dv01(bond, y_pt, settle_d, flows)
            flag: Literal["OK", "LOW_CONFIDENCE"] = (
                "LOW_CONFIDENCE" if flags[i] == "LOW_CONFIDENCE" else "OK"
            )
            row_f = {str(k): float(v) for k, v in records_dict[i].items()}
            expl = _format_explanation(
                bond,
                row_f,
                float(s_pt[i]),
                float(s_lo[i]),
                float(s_hi[i]),
                flag,
                reasons_list[i],
                fb_list[i],
            )
            out.append(
                Valuation(
                    isin=bond.isin,
                    as_of=as_of_dates[i],
                    settlement_date=settle_d,
                    price=p_pt,
                    price_lo=p_lo,
                    price_hi=p_hi,
                    yield_spread_bps=float(s_pt[i]),
                    spread_lo_bps=float(s_lo[i]),
                    spread_hi_bps=float(s_hi[i]),
                    ytm=y_pt,
                    rf_yield=rf,
                    modified_duration=mod_dur,
                    convexity=conv,
                    dv01=dv,
                    alpha=eff_alpha,
                    confidence_flag=flag,
                    explanation=expl,
                )
            )
        return out
