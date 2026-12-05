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
from valuation.conventions import DayCount, settlement_date, year_fraction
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


@dataclass
class _PeerPoint:
    trade_date: date
    ttm_years: float
    log_amt: float
    spread_bps: float
    volume: float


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
        # Fallback to latest curve strictly <= d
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
        ttm = year_fraction(tr.settlement_date, bond.maturity_date, DayCount.ACT_365F)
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


class PointInTimeFeatureStore:
    """Streaming, strictly causal feature store indexed chronologically by trade history."""

    def __init__(self, lookback_days: int = 45) -> None:
        self.lookback_days = lookback_days
        self._bond_hist: dict[str, _BondHistory] = {}
        self._issuer_hist: dict[str, _IssuerHistory] = {}
        self._rs_peers: dict[tuple[str, str], deque[_PeerPoint]] = defaultdict(deque)
        self._r_peers: dict[str, deque[_PeerPoint]] = defaultdict(deque)
        self._mkt_recent: deque[tuple[date, float, str]] = deque()
        self._latest_date_ingested: date | None = None

    def _prune(self, as_of: date) -> None:
        """Evict peer points older than `lookback_days` relative to `as_of`."""
        cutoff_days = self.lookback_days
        for dq in self._rs_peers.values():
            while dq and (as_of - dq[0].trade_date).days > cutoff_days:
                dq.popleft()
        for dq in self._r_peers.values():
            while dq and (as_of - dq[0].trade_date).days > cutoff_days:
                dq.popleft()
        while self._mkt_recent and (as_of - self._mkt_recent[0][0]).days > 7:
            self._mkt_recent.popleft()

    def ingest_record(self, rec: ObservedTradeRecord) -> None:
        """Update internal causal state with a trade executed prior to future queries."""
        td = rec.trade.trade_date
        if self._latest_date_ingested is not None and td < self._latest_date_ingested:
            raise ValueError(
                f"Records must be ingested chronologically; got {td} < {self._latest_date_ingested}"
            )
        self._latest_date_ingested = td
        bond = rec.bond

        # Bond history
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

        # Issuer residual over rating base spread
        r_idx = RATING_TO_IDX.get(bond.rating, 3)
        base_r = RATING_BASE_SPREAD_BPS[r_idx]
        resid = float(np.clip(rec.spread_bps - base_r, -300.0, 500.0))
        ih = self._issuer_hist.get(bond.issuer)
        if ih is None:
            self._issuer_hist[bond.issuer] = _IssuerHistory(ewma_residual_bps=resid, count=1)
        else:
            ih.ewma_residual_bps = 0.35 * resid + 0.65 * ih.ewma_residual_bps
            ih.count += 1

        # Peer buckets
        pt = _PeerPoint(
            trade_date=td,
            ttm_years=rec.ttm_years,
            log_amt=float(np.log1p(bond.amount_outstanding / 1e6)),
            spread_bps=rec.spread_bps,
            volume=rec.trade.volume,
        )
        self._rs_peers[(bond.rating, bond.sector)].append(pt)
        self._r_peers[bond.rating].append(pt)
        self._mkt_recent.append((td, rec.spread_bps - base_r, bond.rating))

    def _kernel_peer_stats(
        self,
        peers: deque[_PeerPoint],
        as_of: date,
        ttm_years: float,
        log_amt: float,
    ) -> tuple[float, float, float]:
        """Compute size- & maturity-kernel weighted spread, std, and count."""
        while peers and (as_of - peers[0].trade_date).days > self.lookback_days:
            peers.popleft()
        if not peers:
            return float("nan"), float("nan"), 0.0

        n = len(peers)
        spreads = np.empty(n, dtype=np.float64)
        weights = np.empty(n, dtype=np.float64)
        for i, p in enumerate(peers):
            age_d = max(1, (as_of - p.trade_date).days)
            dt_ttm = (p.ttm_years - ttm_years) / 3.0
            dt_amt = (p.log_amt - log_amt) / 1.2
            w = np.exp(-0.5 * (dt_ttm * dt_ttm + dt_amt * dt_amt) - age_d / 14.0) * (
                0.5 + 0.5 * np.tanh(p.log_amt / 6.0)
            )
            spreads[i] = p.spread_bps
            weights[i] = w

        # Robustly winsorize extreme 1% bad prints among peers when >= 5 peers exist
        if n >= 5:
            med = float(np.median(spreads))
            mad = float(np.median(np.abs(spreads - med))) * 1.4826
            scale = max(mad, 15.0)
            inliers = np.abs(spreads - med) <= 4.0 * scale
            if np.any(inliers):
                spreads = spreads[inliers]
                weights = weights[inliers]

        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            mean_s = float(np.median(spreads))
        else:
            mean_s = float(np.dot(weights, spreads) / w_sum)
        std_s = float(np.std(spreads)) if spreads.size > 1 else 25.0
        return mean_s, std_s, float(n)

    def _market_factor(self, as_of: date) -> float:
        while self._mkt_recent and (as_of - self._mkt_recent[0][0]).days > 7:
            self._mkt_recent.popleft()
        if not self._mkt_recent:
            return 0.0
        vals = np.array([x[1] for x in self._mkt_recent], dtype=np.float64)
        return float(np.median(vals))

    def build_row(
        self, bond: Bond, as_of: date, settle_date: date | None = None
    ) -> dict[str, float]:
        """Build causal feature dictionary for `(bond, as_of)` using strictly `< as_of` trades."""
        settle_d = (
            settle_date
            if settle_date is not None
            else settlement_date(as_of, settle_days=2, holiday_calendar=bond.calendar)
        )
        r_idx = float(RATING_TO_IDX.get(bond.rating, -1))
        s_idx = float(SECTOR_TO_IDX.get(bond.sector, -1))
        sen_idx = float(SENIORITY_TO_IDX.get(bond.seniority, -1))
        ttm = max(0.0, year_fraction(settle_d, bond.maturity_date, DayCount.ACT_365F))
        age = max(0.0, year_fraction(bond.issue_date, as_of, DayCount.ACT_365F))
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

        rs_mean, rs_std, rs_cnt = self._kernel_peer_stats(
            self._rs_peers[(bond.rating, bond.sector)], as_of, ttm, log_amt
        )
        r_mean, r_std, r_cnt = self._kernel_peer_stats(
            self._r_peers[bond.rating], as_of, ttm, log_amt
        )
        peer_comp = rs_mean if rs_cnt >= 2.0 else r_mean
        if np.isnan(peer_comp):
            peer_comp = RATING_BASE_SPREAD_BPS[int(max(0, min(5, r_idx)))]
        peer_std = rs_std if rs_cnt >= 2.0 else (r_std if r_cnt >= 1.0 else 30.0)
        if np.isnan(peer_std):
            peer_std = 30.0

        ih = self._issuer_hist.get(bond.issuer)
        issuer_resid = ih.ewma_residual_bps if ih is not None else float("nan")
        mkt_factor = self._market_factor(as_of)

        eff_staleness = 60.0 if np.isnan(staleness) else min(staleness, 180.0)
        eff_r = max(0.0, r_idx)
        size_factor = float(np.exp(-0.25 * (log_amt - np.log1p(300.0))))
        bid_ask_proxy = (2.5 + 3.0 * eff_r) * size_factor * (1.0 + 0.005 * eff_staleness)

        return {
            "rating_ordinal": r_idx,
            "sector_idx": s_idx,
            "seniority_idx": sen_idx,
            "ttm_years": ttm,
            "coupon_rate": bond.coupon_rate,
            "log_amount_outstanding": log_amt,
            "bond_age_years": age,
            "staleness_days": staleness,
            "has_prior_trade": has_prior,
            "trade_count_30d": cnt_30,
            "last_bond_spread_bps": last_s,
            "ewma_bond_spread_bps": ewma_s,
            "peer_comp_spread_bps": peer_comp,
            "peer_rating_spread_bps": r_mean,
            "peer_spread_std_bps": peer_std,
            "peer_count": rs_cnt,
            "issuer_residual_bps": issuer_resid,
            "market_spread_factor_bps": mkt_factor,
            "bid_ask_proxy_bps": bid_ask_proxy,
        }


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

    rows: list[dict[str, float]] = []
    targets = np.empty(len(sorted_recs), dtype=np.float64)

    idx = 0
    n = len(sorted_recs)
    while idx < n:
        cur_date = sorted_recs[idx].trade.trade_date
        store._prune(cur_date)
        day_end = idx
        while day_end < n and sorted_recs[day_end].trade.trade_date == cur_date:
            rec = sorted_recs[day_end]
            rows.append(store.build_row(rec.bond, cur_date, settle_date=rec.trade.settlement_date))
            targets[day_end] = rec.spread_bps
            day_end += 1

        for j in range(idx, day_end):
            store.ingest_record(sorted_recs[j])
        idx = day_end

    df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    return df, targets, store
