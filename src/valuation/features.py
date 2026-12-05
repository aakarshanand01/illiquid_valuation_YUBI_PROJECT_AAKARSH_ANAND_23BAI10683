"""Strictly leak-free point-in-time feature builder for fixed-income valuation.

Every feature computed for valuation date `as_of` uses ONLY observed trades with
`trade_date < as_of` (strictly earlier calendar dates) so future or same-day trades
can never leak into predictions.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from valuation.bond import Bond, CashFlow, generate_cash_flows
from valuation.conventions import settlement_date
from valuation.curve import YieldCurve
from valuation.pricing import yield_to_maturity
from valuation.synthetic import (
    RATING_BASE_SPREAD_BPS,
    RATING_TO_IDX,
    SECTOR_TO_IDX,
    SENIORITIES,
    Trade,
)

FEATURE_COLUMNS: tuple[str, ...] = (
    "rating_ordinal",
    "sector_idx",
    "seniority_idx",
    "ttm_years",
    "coupon_rate",
    "log_amount_outstanding",
    "bond_age_years",
    "staleness_days",
    "has_prior_trade",
    "trade_count_30d",
    "last_bond_spread_bps",
    "ewma_bond_spread_bps",
    "peer_comp_spread_bps",
    "peer_rating_spread_bps",
    "peer_spread_std_bps",
    "peer_count",
    "issuer_residual_bps",
    "market_spread_factor_bps",
    "bid_ask_proxy_bps",
)

SENIORITY_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SENIORITIES)}


@dataclass(frozen=True)
class ObservedTradeRecord:
    """Trade enriched with its observable yield-to-maturity and spread over benchmark curve."""

    trade: Trade
    bond: Bond
    ttm_years: float
    rf_yield: float
    ytm: float
    spread_bps: float


@dataclass(frozen=True)
class _PeerPoint:
    ord_day: int
    ttm_years: float
    log_amt: float
    spread_bps: float


@dataclass(frozen=True)
class _PeerSnapshot:
    """Vectorized daily snapshot of an inlier-filtered peer bucket."""

    as_of_ord: int
    ttms: NDArray[np.float64]
    log_amts: NDArray[np.float64]
    spreads: NDArray[np.float64]
    base_weights: NDArray[np.float64]
    std_bps: float
    raw_count: float


@dataclass
class _BondHistory:
    last_trade_date: date
    last_spread_bps: float
    ewma_spread_bps: float
    recent_dates: deque[date]


@dataclass
class _IssuerHistory:
    ewma_residual_bps: float
    count: int


def enrich_trades_with_spreads(
    trades: list[Trade],
    bonds: dict[str, Bond],
    curves: dict[date, YieldCurve],
    flows_cache: dict[str, tuple[CashFlow, ...]] | None = None,
) -> list[ObservedTradeRecord]:
    """Convert observed clean prices to YTM and spread over the benchmark curve `r(T)`."""
    cache = flows_cache if flows_cache is not None else {}
    sorted_curves_dates = sorted(curves.keys())

    def _get_curve(d: date) -> YieldCurve:
        if d in curves:
            return curves[d]
        idx = int(np.searchsorted(sorted_curves_dates, d, side="right")) - 1
        idx = max(0, idx)
        return curves[sorted_curves_dates[idx]]

    records: list[ObservedTradeRecord] = []
    for tr in sorted(trades, key=lambda t: (t.trade_date, t.trade_id)):
        bond = bonds.get(tr.isin)
        if bond is None or tr.settlement_date >= bond.maturity_date:
            continue
        if bond.isin not in cache:
            cache[bond.isin] = generate_cash_flows(bond)
        flows = cache[bond.isin]
        ytm = yield_to_maturity(
            bond, tr.clean_price, tr.settlement_date, is_clean=True, cash_flows=flows
        )
        ttm = float((bond.maturity_date - tr.settlement_date).days) / 365.0
        curve = _get_curve(tr.trade_date)
        rf = curve.rate(ttm)
        spread_bps = (ytm - rf) * 1e4
        records.append(
            ObservedTradeRecord(
                trade=tr,
                bond=bond,
                ttm_years=ttm,
                rf_yield=rf,
                ytm=ytm,
                spread_bps=spread_bps,
            )
        )
    return records


def _build_snapshot(peers: deque[_PeerPoint], as_of_ord: int, lookback_days: int) -> _PeerSnapshot:
    while peers and (as_of_ord - peers[0].ord_day) > lookback_days:
        peers.popleft()
    n = len(peers)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return _PeerSnapshot(as_of_ord, empty, empty, empty, empty, float("nan"), 0.0)

    rows = [(p.ord_day, p.ttm_years, p.log_amt, p.spread_bps) for p in peers]
    mat = np.asarray(rows, dtype=np.float64)
    days_arr = mat[:, 0]
    ttms = mat[:, 1]
    log_amts = mat[:, 2]
    spreads = mat[:, 3]

    ages = np.maximum(1.0, float(as_of_ord) - days_arr)
    base_w = np.exp(-ages / 14.0) * (0.5 + 0.5 * np.tanh(log_amts / 6.0))

    if n >= 5:
        med = float(np.median(spreads))
        mad = float(np.median(np.abs(spreads - med))) * 1.4826
        scale = max(mad, 15.0)
        inliers = np.abs(spreads - med) <= 4.0 * scale
        if np.any(inliers):
            ttms = ttms[inliers]
            log_amts = log_amts[inliers]
            spreads = spreads[inliers]
            base_w = base_w[inliers]

    std_bps = float(np.std(spreads)) if spreads.size > 1 else 25.0
    return _PeerSnapshot(as_of_ord, ttms, log_amts, spreads, base_w, std_bps, float(n))


def _eval_snapshot(
    snap: _PeerSnapshot,
    ttm_years: float,
    log_amt: float,
) -> tuple[float, float, float]:
    if snap.raw_count == 0.0:
        return float("nan"), float("nan"), 0.0
    dt_ttm = (snap.ttms - ttm_years) / 3.0
    dt_amt = (snap.log_amts - log_amt) / 1.2
    weights = snap.base_weights * np.exp(-0.5 * (dt_ttm * dt_ttm + dt_amt * dt_amt))
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        mean_s = float(np.median(snap.spreads))
    else:
        mean_s = float(np.dot(weights, snap.spreads) / w_sum)
    return mean_s, snap.std_bps, snap.raw_count


class PointInTimeFeatureStore:
    """Streaming, strictly causal feature store indexed chronologically by trade history."""

    def __init__(self, lookback_days: int = 45) -> None:
        self.lookback_days = lookback_days
        self._bond_hist: dict[str, _BondHistory] = {}
        self._issuer_hist: dict[str, _IssuerHistory] = {}
        self._rs_peers: dict[tuple[str, str], deque[_PeerPoint]] = defaultdict(deque)
        self._r_peers: dict[str, deque[_PeerPoint]] = defaultdict(deque)
        self._mkt_recent: deque[tuple[int, float]] = deque()
        self._latest_date_ingested: date | None = None
        # Per-day snapshot caches (invalidated automatically upon ingest_record)
        self._rs_cache: dict[tuple[str, str], _PeerSnapshot] = {}
        self._r_cache: dict[str, _PeerSnapshot] = {}
        self._mkt_cache: tuple[int, float] | None = None

    def _invalidate_caches(self) -> None:
        self._rs_cache.clear()
        self._r_cache.clear()
        self._mkt_cache = None

    def _prune(self, as_of: date) -> None:
        """Evict peer points older than `lookback_days` relative to `as_of`."""
        as_of_ord = as_of.toordinal()
        cutoff = self.lookback_days
        for dq in self._rs_peers.values():
            while dq and (as_of_ord - dq[0].ord_day) > cutoff:
                dq.popleft()
        for dq in self._r_peers.values():
            while dq and (as_of_ord - dq[0].ord_day) > cutoff:
                dq.popleft()
        while self._mkt_recent and (as_of_ord - self._mkt_recent[0][0]) > 7:
            self._mkt_recent.popleft()
        self._invalidate_caches()

    def ingest_record(self, rec: ObservedTradeRecord) -> None:
        """Update internal causal state with a trade executed prior to future queries."""
        td = rec.trade.trade_date
        if self._latest_date_ingested is not None and td < self._latest_date_ingested:
            raise ValueError(
                f"Records must be ingested chronologically; got {td} < {self._latest_date_ingested}"
            )
        self._latest_date_ingested = td
        self._invalidate_caches()
        bond = rec.bond

        bh = self._bond_hist.get(bond.isin)
        if bh is None:
            dq_dates: deque[date] = deque([td])
            self._bond_hist[bond.isin] = _BondHistory(
                last_trade_date=td,
                last_spread_bps=rec.spread_bps,
                ewma_spread_bps=rec.spread_bps,
                recent_dates=dq_dates,
            )
        else:
            bh.last_trade_date = td
            bh.last_spread_bps = rec.spread_bps
            bh.ewma_spread_bps = 0.55 * rec.spread_bps + 0.45 * bh.ewma_spread_bps
            bh.recent_dates.append(td)
            while bh.recent_dates and (td - bh.recent_dates[0]).days > 30:
                bh.recent_dates.popleft()

        r_idx = RATING_TO_IDX.get(bond.rating, 3)
        base_r = RATING_BASE_SPREAD_BPS[r_idx]
        resid = float(np.clip(rec.spread_bps - base_r, -300.0, 500.0))
        ih = self._issuer_hist.get(bond.issuer)
        if ih is None:
            self._issuer_hist[bond.issuer] = _IssuerHistory(ewma_residual_bps=resid, count=1)
        else:
            ih.ewma_residual_bps = 0.35 * resid + 0.65 * ih.ewma_residual_bps
            ih.count += 1

        ord_d = td.toordinal()
        pt = _PeerPoint(
            ord_day=ord_d,
            ttm_years=rec.ttm_years,
            log_amt=float(np.log1p(bond.amount_outstanding / 1e6)),
            spread_bps=rec.spread_bps,
        )
        self._rs_peers[(bond.rating, bond.sector)].append(pt)
        self._r_peers[bond.rating].append(pt)
        self._mkt_recent.append((ord_d, rec.spread_bps - base_r))

    def _get_rs_snapshot(self, rating: str, sector: str, as_of_ord: int) -> _PeerSnapshot:
        key = (rating, sector)
        snap = self._rs_cache.get(key)
        if snap is not None and snap.as_of_ord == as_of_ord:
            return snap
        snap = _build_snapshot(self._rs_peers[key], as_of_ord, self.lookback_days)
        self._rs_cache[key] = snap
        return snap

    def _get_r_snapshot(self, rating: str, as_of_ord: int) -> _PeerSnapshot:
        snap = self._r_cache.get(rating)
        if snap is not None and snap.as_of_ord == as_of_ord:
            return snap
        snap = _build_snapshot(self._r_peers[rating], as_of_ord, self.lookback_days)
        self._r_cache[rating] = snap
        return snap

    def _market_factor(self, as_of_ord: int) -> float:
        if self._mkt_cache is not None and self._mkt_cache[0] == as_of_ord:
            return self._mkt_cache[1]
        while self._mkt_recent and (as_of_ord - self._mkt_recent[0][0]) > 7:
            self._mkt_recent.popleft()
        if not self._mkt_recent:
            val = 0.0
        else:
            vals = np.fromiter(
                (x[1] for x in self._mkt_recent),
                dtype=np.float64,
                count=len(self._mkt_recent),
            )
            val = float(np.median(vals))
        self._mkt_cache = (as_of_ord, val)
        return val

    def _build_values(
        self, bond: Bond, as_of: date, settle_date: date | None = None
    ) -> tuple[float, ...]:
        """Compute causal 19-feature tuple in `FEATURE_COLUMNS` order."""
        settle_d = (
            settle_date
            if settle_date is not None
            else settlement_date(as_of, settle_days=2, holiday_calendar=bond.calendar)
        )
        as_of_ord = as_of.toordinal()
        r_idx = float(RATING_TO_IDX.get(bond.rating, -1))
        s_idx = float(SECTOR_TO_IDX.get(bond.sector, -1))
        sen_idx = float(SENIORITY_TO_IDX.get(bond.seniority, -1))
        ttm = max(0.0, float((bond.maturity_date - settle_d).days) / 365.0)
        age = max(0.0, float((as_of - bond.issue_date).days) / 365.0)
        log_amt = float(np.log1p(bond.amount_outstanding / 1e6))

        bh = self._bond_hist.get(bond.isin)
        if bh is None:
            staleness = float("nan")
            has_prior = 0.0
            cnt_30 = 0.0
            last_s = float("nan")
            ewma_s = float("nan")
        else:
            staleness = float(max(1, (as_of - bh.last_trade_date).days))
            has_prior = 1.0
            while bh.recent_dates and (as_of - bh.recent_dates[0]).days > 30:
                bh.recent_dates.popleft()
            cnt_30 = float(len(bh.recent_dates))
            last_s = bh.last_spread_bps
            ewma_s = bh.ewma_spread_bps

        rs_snap = self._get_rs_snapshot(bond.rating, bond.sector, as_of_ord)
        r_snap = self._get_r_snapshot(bond.rating, as_of_ord)
        rs_mean, rs_std, rs_cnt = _eval_snapshot(rs_snap, ttm, log_amt)
        r_mean, r_std, r_cnt = _eval_snapshot(r_snap, ttm, log_amt)

        peer_comp = rs_mean if rs_cnt >= 2.0 else r_mean
        if np.isnan(peer_comp):
            peer_comp = RATING_BASE_SPREAD_BPS[int(max(0, min(5, r_idx)))]
        peer_std = rs_std if rs_cnt >= 2.0 else (r_std if r_cnt >= 1.0 else 30.0)
        if np.isnan(peer_std):
            peer_std = 30.0

        ih = self._issuer_hist.get(bond.issuer)
        issuer_resid = ih.ewma_residual_bps if ih is not None else float("nan")
        mkt_factor = self._market_factor(as_of_ord)

        eff_staleness = 60.0 if np.isnan(staleness) else min(staleness, 180.0)
        eff_r = max(0.0, r_idx)
        size_factor = float(np.exp(-0.25 * (log_amt - np.log1p(300.0))))
        bid_ask_proxy = (2.5 + 3.0 * eff_r) * size_factor * (1.0 + 0.005 * eff_staleness)

        return (
            r_idx,
            s_idx,
            sen_idx,
            ttm,
            bond.coupon_rate,
            log_amt,
            age,
            staleness,
            has_prior,
            cnt_30,
            last_s,
            ewma_s,
            peer_comp,
            r_mean,
            peer_std,
            rs_cnt,
            issuer_resid,
            mkt_factor,
            bid_ask_proxy,
        )

    def build_row(
        self, bond: Bond, as_of: date, settle_date: date | None = None
    ) -> dict[str, float]:
        """Build causal feature dictionary for `(bond, as_of)` using strictly `< as_of` trades."""
        vals = self._build_values(bond, as_of, settle_date=settle_date)
        return dict(zip(FEATURE_COLUMNS, vals, strict=True))


def build_feature_table(
    records: list[ObservedTradeRecord],
    lookback_days: int = 45,
) -> tuple[pd.DataFrame, NDArray[np.float64], PointInTimeFeatureStore]:
    """Chronologically build causal features for all `records` without any future leakage.

    All trades on date `d` have their features computed BEFORE any trade on date `d`
    is ingested into the store. Returns `(features_df, target_spreads_bps, final_store)`.
    """
    sorted_recs = sorted(records, key=lambda r: (r.trade.trade_date, r.trade.trade_id))
    store = PointInTimeFeatureStore(lookback_days=lookback_days)

    n = len(sorted_recs)
    mat = np.empty((n, len(FEATURE_COLUMNS)), dtype=np.float64)
    targets = np.empty(n, dtype=np.float64)

    idx = 0
    while idx < n:
        cur_date = sorted_recs[idx].trade.trade_date
        store._prune(cur_date)
        day_end = idx
        while day_end < n and sorted_recs[day_end].trade.trade_date == cur_date:
            rec = sorted_recs[day_end]
            mat[day_end] = store._build_values(
                rec.bond, cur_date, settle_date=rec.trade.settlement_date
            )
            targets[day_end] = rec.spread_bps
            day_end += 1

        for j in range(idx, day_end):
            store.ingest_record(sorted_recs[j])
        idx = day_end

    df = pd.DataFrame(mat, columns=list(FEATURE_COLUMNS))
    return df, targets, store
