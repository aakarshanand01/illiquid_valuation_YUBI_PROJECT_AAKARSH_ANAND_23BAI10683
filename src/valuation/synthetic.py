"""Seeded synthetic fixed-income market simulator and real CSV dataset loader.

Exposes all generative knobs via `SimulatorConfig` so evaluation cannot overfit
to fixed spreads, noise scales, or regime parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from valuation.bond import Bond, CashFlow, CouponType, generate_cash_flows
from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    HolidayCalendar,
    settlement_date,
    year_fraction,
)
from valuation.curve import NSSParameters, YieldCurve, evaluate_nss, fit_nss
from valuation.pricing import _future_flows_and_times, clean_price_from_yield

RATINGS: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B")
RATING_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(RATINGS)}
RATING_BASE_SPREAD_BPS: tuple[float, ...] = (35.0, 55.0, 85.0, 135.0, 270.0, 460.0)

SECTORS: tuple[str, ...] = (
    "FINANCIALS",
    "TECH",
    "INDUSTRIALS",
    "UTILITIES",
    "ENERGY",
    "HEALTHCARE",
    "CONSUMER",
    "TELECOM",
    "MATERIALS",
    "REAL_ESTATE",
)
SECTOR_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SECTORS)}

SENIORITIES: tuple[str, ...] = ("SECURED", "SENIOR_UNSECURED", "SUBORDINATED")
SENIORITY_SPREAD_BPS: dict[str, float] = {
    "SECURED": -15.0,
    "SENIOR_UNSECURED": 0.0,
    "SUBORDINATED": 35.0,
}

BENCHMARK_TENORS: NDArray[np.float64] = np.array(
    [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0],
    dtype=np.float64,
)


@dataclass(frozen=True)
class Trade:
    """Observed secondary-market bond trade (strictly observable information only)."""

    trade_id: str
    isin: str
    trade_date: date
    settlement_date: date
    clean_price: float
    volume: float


@dataclass(frozen=True)
class SimulatorConfig:
    """Configurable parameters for the synthetic fixed-income market simulator."""

    seed: int = 42
    n_bonds: int = 3000
    n_issuers: int = 150
    n_days: int = 750
    start_date: date = date(2023, 1, 2)
    noise_scale_bps: float = 12.0
    student_t_df: float = 4.0
    bad_print_rate: float = 0.01
    bad_print_shock_bps: float = 150.0
    jump_intensity: float = 0.008
    jump_mean_bps: float = 45.0
    regime_shift_day: int | None = None
    regime_shift_bps: float = 150.0
    downgrade_shock_day: int | None = None
    downgrade_frac: float = 0.10
    trade_rate_scale: float = 1.0
    held_out_issuer_frac: float = 0.10
    purge_gap_days: int = 30
    train_frac: float = 0.60
    cal_frac: float = 0.20


@dataclass(frozen=True)
class MarketDataset:
    """Container holding bonds, observed trades, daily curves, and optional ground truth."""

    bonds: dict[str, Bond]
    trades: list[Trade]
    curves: dict[date, YieldCurve]
    business_days: tuple[date, ...]
    train_end_date: date
    cal_start_date: date
    cal_end_date: date
    test_start_date: date
    held_out_issuers: frozenset[str] = field(default_factory=frozenset)
    ground_truth: pd.DataFrame | None = None
    illiquid_eval: pd.DataFrame | None = None


def _generate_business_days(start: date, n_days: int, cal: HolidayCalendar) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < n_days:
        if cal.is_business_day(cur):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def simulate_market(config: SimulatorConfig | None = None) -> MarketDataset:
    """Simulate a full fixed-income universe, benchmark curves, trades, and latent truth.

    Same `config` produces deterministic, reproducible outputs across runs.
    """
    cfg = config if config is not None else SimulatorConfig()
    rng = np.random.default_rng(cfg.seed)
    cal = HolidayCalendar()
    bdays = _generate_business_days(cfg.start_date, cfg.n_days, cal)
    end_date = bdays[-1]

    # 1. Issuer & Bond Universe
    n_issuers = cfg.n_issuers
    n_bonds = cfg.n_bonds
    issuer_names = [f"ISS{i:04d}" for i in range(n_issuers)]
    n_held_out = max(1, int(round(n_issuers * cfg.held_out_issuer_frac)))
    held_out_idx = set(rng.choice(n_issuers, size=n_held_out, replace=False).tolist())
    held_out_issuers = frozenset(issuer_names[i] for i in held_out_idx)

    issuer_sector_idx = rng.integers(0, len(SECTORS), size=n_issuers)
    issuer_rating_idx = rng.choice(
        len(RATINGS),
        size=n_issuers,
        p=[0.06, 0.14, 0.28, 0.30, 0.14, 0.08],
    )
    sector_effects = rng.normal(0.0, 18.0, size=len(SECTORS))
    issuer_effects = rng.normal(0.0, 25.0, size=n_issuers)

    bond_issuer_idx = rng.integers(0, n_issuers, size=n_bonds)
    # Occasional 1-notch rating jitter around issuer rating
    rating_jitter = rng.choice([-1, 0, 0, 0, 1], size=n_bonds)
    bond_rating_idx = np.clip(
        issuer_rating_idx[bond_issuer_idx] + rating_jitter, 0, len(RATINGS) - 1
    )
    bond_sector_idx = issuer_sector_idx[bond_issuer_idx]
    bond_seniority_idx = rng.choice(len(SENIORITIES), size=n_bonds, p=[0.15, 0.72, 0.13])

    # Skewed issue sizes ($40M to $2.5B) so small issues trade rarely
    amt_out = np.exp(rng.normal(np.log(320e6), 0.95, size=n_bonds))
    amt_out = np.clip(amt_out, 40e6, 2.5e9)

    # Issue dates (0..3y before start) and maturities (0.5..15y after end_date)
    age_days_at_start = rng.integers(30, 1100, size=n_bonds)
    tenor_years_at_end = rng.uniform(0.5, 15.0, size=n_bonds)

    bonds: dict[str, Bond] = {}
    bond_list: list[Bond] = []
    flows_cache: list[tuple[CashFlow, ...]] = []
    base_spreads = np.empty(n_bonds, dtype=np.float64)

    for b_idx in range(n_bonds):
        iss_idx = int(bond_issuer_idx[b_idx])
        r_idx = int(bond_rating_idx[b_idx])
        s_idx = int(bond_sector_idx[b_idx])
        sen = SENIORITIES[int(bond_seniority_idx[b_idx])]
        issue_d = cfg.start_date - timedelta(days=int(age_days_at_start[b_idx]))
        mat_days = int(round(tenor_years_at_end[b_idx] * 365.25))
        mat_d = end_date + timedelta(days=mat_days)
        # Keep coupon realistic near rating yield
        raw_cpn = 0.035 + RATING_BASE_SPREAD_BPS[r_idx] / 1e4 + rng.normal(0, 0.008)
        cpn = float(np.round(np.clip(raw_cpn, 0.015, 0.11), 4))
        dc = DayCount.THIRTY_360_US if b_idx % 5 != 0 else DayCount.ACT_ACT_ISDA
        freq = Frequency.SEMI_ANNUAL if b_idx % 4 != 0 else Frequency.ANNUAL
        bond = Bond(
            isin=f"SYN{b_idx:06d}",
            issuer=issuer_names[iss_idx],
            sector=SECTORS[s_idx],
            rating=RATINGS[r_idx],
            issue_date=issue_d,
            maturity_date=mat_d,
            coupon_rate=cpn,
            face_value=100.0,
            frequency=freq,
            day_count=dc,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            coupon_type=CouponType.BULLET,
            seniority=sen,
            amount_outstanding=float(amt_out[b_idx]),
            calendar=cal,
        )
        bonds[bond.isin] = bond
        bond_list.append(bond)
        flows_cache.append(generate_cash_flows(bond))
        base_spreads[b_idx] = (
            RATING_BASE_SPREAD_BPS[r_idx]
            + sector_effects[s_idx]
            + issuer_effects[iss_idx]
            + SENIORITY_SPREAD_BPS[sen]
        )

    # 2. Simulate daily 3-factor NS benchmark curve + market spread factor
    curves: dict[date, YieldCurve] = {}
    b0 = 0.044
    b1 = -0.012
    b2 = 0.004
    tau1 = 1.8
    tau2 = 5.5

    mkt_factor = np.zeros(cfg.n_days, dtype=np.float64)
    jump_state = 0.0
    m_cur = 0.0

    # Downgrade shock selection (optional stress test)
    downgrade_mask = np.zeros(n_bonds, dtype=bool)
    if cfg.downgrade_shock_day is not None:
        n_dg = max(1, int(round(n_bonds * cfg.downgrade_frac)))
        dg_idx = rng.choice(n_bonds, size=n_dg, replace=False)
        downgrade_mask[dg_idx] = True

    # 3. Simulate Poisson trades day-by-day
    base_lambda = (
        cfg.trade_rate_scale
        * 0.10
        * np.power(amt_out / 1e9, 1.35)
        * np.exp(-0.18 * bond_rating_idx)
    )
    base_lambda = np.clip(base_lambda, 0.0025, 0.25)

    last_trade_day = rng.integers(-60, 0, size=n_bonds)
    trades: list[Trade] = []
    truth_rows: list[dict[str, object]] = []
    illiquid_rows: list[dict[str, object]] = []

    train_end_idx = max(1, int(round(cfg.train_frac * cfg.n_days)))
    eff_purge = min(cfg.purge_gap_days, max(0, cfg.n_days - train_end_idx - 2))
    cal_start_idx = min(cfg.n_days - 2, train_end_idx + eff_purge)
    cal_end_idx = min(
        cfg.n_days - 1,
        max(cal_start_idx + 1, int(round((cfg.train_frac + cfg.cal_frac) * cfg.n_days))),
    )
    test_start_idx = min(cfg.n_days - 1, cal_end_idx)

    t_scale_unit = np.sqrt(cfg.student_t_df / max(cfg.student_t_df - 2.0, 1.0))
    trade_counter = 0

    for d_idx, trade_d in enumerate(bdays):
        # Evolve 3-factor Nelson-Siegel AR(1)
        b0 = 0.992 * b0 + 0.008 * 0.045 + float(rng.normal(0.0, 0.00045))
        b1 = 0.985 * b1 + 0.015 * (-0.010) + float(rng.normal(0.0, 0.00055))
        b2 = 0.980 * b2 + 0.020 * 0.004 + float(rng.normal(0.0, 0.00070))
        true_params = NSSParameters(beta0=b0, beta1=b1, beta2=b2, beta3=0.0, tau1=tau1, tau2=tau2)
        bench_y = evaluate_nss(BENCHMARK_TENORS, true_params) + rng.normal(
            0.0, 1e-4, size=BENCHMARK_TENORS.size
        )
        curve = fit_nss(BENCHMARK_TENORS, bench_y, initial_params=true_params)
        curves[trade_d] = curve

        # Evolve common market spread factor + jump regime
        if rng.random() < cfg.jump_intensity:
            jump_state += float(rng.exponential(cfg.jump_mean_bps))
        jump_state *= 0.92
        m_cur = 0.985 * m_cur + float(rng.normal(0.0, 4.5))
        regime_add = (
            cfg.regime_shift_bps
            if (cfg.regime_shift_day is not None and d_idx >= cfg.regime_shift_day)
            else 0.0
        )
        mkt_factor[d_idx] = m_cur + jump_state + regime_add

        settle_d = settlement_date(trade_d, settle_days=2, holiday_calendar=cal)
        # Poisson trade indicator per bond
        arrived = rng.random(n_bonds) < base_lambda
        arriving_indices = np.flatnonzero(arrived)

        # Apply downgrade spread shock after downgrade_shock_day
        dg_active = cfg.downgrade_shock_day is not None and d_idx >= cfg.downgrade_shock_day

        for b_idx_np in arriving_indices:
            b_idx = int(b_idx_np)
            bond = bond_list[b_idx]
            if settle_d >= bond.maturity_date:
                continue
            r_eff = int(bond_rating_idx[b_idx])
            dg_bump = 0.0
            if dg_active and downgrade_mask[b_idx]:
                r_eff = min(len(RATINGS) - 1, r_eff + 2)
                dg_bump = 140.0

            ttm = year_fraction(settle_d, bond.maturity_date, DayCount.ACT_365F)
            rf_yield = curve.rate(ttm)
            slope_bps = 4.5 * np.log1p(ttm) * (1.0 + 0.35 * r_eff)
            latent_spread = float(
                base_spreads[b_idx] + slope_bps + mkt_factor[d_idx] + dg_bump
            )
            staleness = float(max(1, d_idx - int(last_trade_day[b_idx])))

            size_ratio = 500e6 / bond.amount_outstanding
            liq_prem = (3.0 + 4.5 * r_eff) * (size_ratio**0.45) + 0.12 * min(staleness, 120.0)
            noise_std = (
                cfg.noise_scale_bps
                * (0.6 + 0.35 * r_eff)
                * (size_ratio**0.35)
                * (1.0 + 0.005 * min(staleness, 120.0))
            )
            t_draw = float(rng.standard_t(cfg.student_t_df)) / t_scale_unit
            bad_print = rng.random() < cfg.bad_print_rate
            bad_shock = (
                float(rng.choice([-1.0, 1.0]) * cfg.bad_print_shock_bps) if bad_print else 0.0
            )
            obs_spread = latent_spread + liq_prem + noise_std * t_draw + bad_shock
            # Guard yield above -1.5% so price stays well-defined
            obs_ytm = max(rf_yield + obs_spread / 1e4, -0.015)
            obs_spread = (obs_ytm - rf_yield) * 1e4

            latent_ytm = max(rf_yield + latent_spread / 1e4, -0.015)
            flows = flows_cache[b_idx]
            amounts, times_years, acc = _future_flows_and_times(bond, settle_d, flows)
            m_freq = float(int(bond.frequency))
            if amounts.size == 0:
                obs_price = bond.face_value
                latent_price = bond.face_value
            else:
                obs_dirty = float(
                    np.dot(amounts, np.power(1.0 + obs_ytm / m_freq, -times_years * m_freq))
                )
                lat_dirty = float(
                    np.dot(amounts, np.power(1.0 + latent_ytm / m_freq, -times_years * m_freq))
                )
                obs_price = obs_dirty - acc
                latent_price = lat_dirty - acc

            trade_counter += 1
            tid = f"TRD{trade_counter:08d}"
            vol = float(np.clip(rng.lognormal(np.log(1.5e6), 0.8), 50_000.0, 25_000_000.0))

            trades.append(
                Trade(
                    trade_id=tid,
                    isin=bond.isin,
                    trade_date=trade_d,
                    settlement_date=settle_d,
                    clean_price=obs_price,
                    volume=vol,
                )
            )
            truth_rows.append(
                {
                    "trade_id": tid,
                    "isin": bond.isin,
                    "issuer": bond.issuer,
                    "trade_date": trade_d,
                    "rf_yield": rf_yield,
                    "obs_spread_bps": obs_spread,
                    "latent_spread_bps": latent_spread,
                    "obs_clean_price": obs_price,
                    "latent_clean_price": latent_price,
                    "staleness_days": staleness,
                    "is_bad_print": bad_print,
                    "is_held_out_issuer": bond.issuer in held_out_issuers,
                }
            )
            last_trade_day[b_idx] = d_idx

        # Sample illiquid non-trading bond-days during test window for latent valuation check
        if d_idx >= test_start_idx and d_idx % 10 == 0:
            stale_mask = (d_idx - last_trade_day) >= 20
            stale_idx = np.flatnonzero(stale_mask & (~arrived))
            if stale_idx.size > 0:
                sample_k = min(30, stale_idx.size)
                chosen = rng.choice(stale_idx, size=sample_k, replace=False)
                for b_idx in chosen:
                    bond = bond_list[int(b_idx)]
                    if settle_d >= bond.maturity_date:
                        continue
                    r_eff = int(bond_rating_idx[b_idx])
                    dg_bump = 140.0 if (dg_active and downgrade_mask[b_idx]) else 0.0
                    if dg_bump > 0.0:
                        r_eff = min(len(RATINGS) - 1, r_eff + 2)
                    ttm = year_fraction(settle_d, bond.maturity_date, DayCount.ACT_365F)
                    rf_yield = curve.rate(ttm)
                    slope_bps = 4.5 * np.log1p(ttm) * (1.0 + 0.35 * r_eff)
                    latent_spread = float(
                        base_spreads[b_idx] + slope_bps + mkt_factor[d_idx] + dg_bump
                    )
                    latent_ytm = max(rf_yield + latent_spread / 1e4, -0.015)
                    latent_price = clean_price_from_yield(
                        bond, latent_ytm, settle_d, flows_cache[int(b_idx)]
                    )
                    illiquid_rows.append(
                        {
                            "isin": bond.isin,
                            "as_of": trade_d,
                            "settlement_date": settle_d,
                            "rf_yield": rf_yield,
                            "latent_spread_bps": latent_spread,
                            "latent_clean_price": latent_price,
                            "staleness_days": float(d_idx - int(last_trade_day[b_idx])),
                        }
                    )

    return MarketDataset(
        bonds=bonds,
        trades=trades,
        curves=curves,
        business_days=tuple(bdays),
        train_end_date=bdays[train_end_idx - 1],
        cal_start_date=bdays[cal_start_idx],
        cal_end_date=bdays[cal_end_idx - 1],
        test_start_date=bdays[test_start_idx],
        held_out_issuers=held_out_issuers,
        ground_truth=pd.DataFrame(truth_rows),
        illiquid_eval=pd.DataFrame(illiquid_rows),
    )


def load_market_csv(
    bonds_csv: Path,
    trades_csv: Path,
    curves_csv: Path,
    purge_gap_days: int = 30,
) -> MarketDataset:
    """Load real market data from CSV files adhering to `data/schema.md`."""
    bonds_df = pd.read_csv(bonds_csv)
    trades_df = pd.read_csv(trades_csv)
    curves_df = pd.read_csv(curves_csv)

    bonds: dict[str, Bond] = {}
    for row in bonds_df.to_dict(orient="records"):
        dc = DayCount(str(row["day_count"]))
        ct = CouponType(str(row["coupon_type"]))
        freq = Frequency(int(row["frequency"]))
        b = Bond(
            isin=str(row["isin"]),
            issuer=str(row["issuer"]),
            sector=str(row["sector"]),
            rating=str(row["rating"]),
            issue_date=date.fromisoformat(str(row["issue_date"])),
            maturity_date=date.fromisoformat(str(row["maturity_date"])),
            coupon_rate=float(row["coupon_rate"]),
            face_value=float(row["face_value"]),
            frequency=freq,
            day_count=dc,
            coupon_type=ct,
            seniority=str(row["seniority"]),
            amount_outstanding=float(row["amount_outstanding"]),
        )
        bonds[b.isin] = b

    curves: dict[date, YieldCurve] = {}
    for d_str, grp in curves_df.groupby("date"):
        d = date.fromisoformat(str(d_str))
        tenors = grp["tenor_years"].to_numpy(dtype=np.float64)
        yields = grp["yield"].to_numpy(dtype=np.float64)
        curves[d] = fit_nss(tenors, yields)

    trades: list[Trade] = []
    for row in trades_df.to_dict(orient="records"):
        trades.append(
            Trade(
                trade_id=str(row["trade_id"]),
                isin=str(row["isin"]),
                trade_date=date.fromisoformat(str(row["trade_date"])),
                settlement_date=date.fromisoformat(str(row["settlement_date"])),
                clean_price=float(row["clean_price"]),
                volume=float(row["volume"]),
            )
        )
    trades.sort(key=lambda t: (t.trade_date, t.trade_id))
    bdays = tuple(sorted(curves.keys()))
    n = len(bdays)
    t_end = int(0.60 * n)
    c_start = min(n - 2, t_end + purge_gap_days)
    c_end = max(c_start + 1, int(0.80 * n))
    return MarketDataset(
        bonds=bonds,
        trades=trades,
        curves=curves,
        business_days=bdays,
        train_end_date=bdays[max(0, t_end - 1)],
        cal_start_date=bdays[c_start],
        cal_end_date=bdays[min(n - 1, c_end - 1)],
        test_start_date=bdays[min(n - 1, c_end)],
    )
