"""Property-based (Hypothesis) and financial/uncertainty invariant tests."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valuation.bond import Bond, CouponType, generate_cash_flows
from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    InvalidBondError,
    SettlementError,
    UnsupportedConventionError,
    year_fraction,
)
from valuation.pricing import (
    PRICE_ROUND_TRIP_TOL,
    accrued_interest,
    clean_price_from_yield,
    convexity,
    dirty_price_from_yield,
    modified_duration,
    yield_to_maturity,
)
from valuation.synthetic import SimulatorConfig, Trade, simulate_market
from valuation.valuer import Valuer


@settings(max_examples=200, deadline=None)
@given(
    coupon=st.floats(min_value=0.0, max_value=0.14, allow_nan=False, allow_infinity=False),
    ytm=st.floats(min_value=-0.02, max_value=0.25, allow_nan=False, allow_infinity=False),
    years=st.integers(min_value=1, max_value=20),
    offset_days=st.integers(min_value=0, max_value=300),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    dc=st.sampled_from(list(DayCount)),
)
def test_hypothesis_bond_pricing_invariants(
    coupon: float,
    ytm: float,
    years: int,
    offset_days: int,
    freq: Frequency,
    dc: DayCount,
) -> None:
    issue = date(2022, 1, 15)
    maturity = date(2022 + years, 1, 15)
    settle = issue + timedelta(days=min(offset_days, (maturity - issue).days - 1))
    bond = Bond(
        isin="HYP001",
        issuer="ISS_HYP",
        sector="TECH",
        rating="A",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cash_flows(bond)
    clean = clean_price_from_yield(bond, ytm, settle, flows)
    dirty = dirty_price_from_yield(bond, ytm, settle, flows)
    acc = accrued_interest(bond, settle, flows)

    assert dirty == pytest.approx(clean + acc, abs=1e-10)
    assert 0.0 <= acc <= bond.face_value * coupon / float(int(freq)) + 1e-9

    ytm_rt = yield_to_maturity(bond, clean, settle, is_clean=True, cash_flows=flows)
    clean_rt = clean_price_from_yield(bond, ytm_rt, settle, flows)
    assert abs(clean_rt - clean) < PRICE_ROUND_TRIP_TOL

    # Strict monotonicity, positive duration, positive convexity
    p_higher_y = clean_price_from_yield(bond, ytm + 0.005, settle, flows)
    assert p_higher_y < clean
    assert modified_duration(bond, ytm, settle, flows) > 0.0
    assert convexity(bond, ytm, settle, flows) > 0.0


def test_10000_random_bonds_round_trip() -> None:
    rng = np.random.default_rng(2026)
    day_counts = list(DayCount)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    max_err = 0.0
    for i in range(10_000):
        years = int(rng.integers(1, 20))
        coupon = float(rng.uniform(0.0, 0.12))
        ytm = float(rng.uniform(-0.01, 0.22))
        freq = freqs[i % len(freqs)]
        dc = day_counts[i % len(day_counts)]
        issue = date(2021, 3, 15)
        maturity = date(2021 + years, 3, 15)
        span = (maturity - issue).days
        settle = issue + timedelta(days=int(rng.integers(0, span)))
        bond = Bond(
            isin=f"RND{i:05d}",
            issuer="RND_ISS",
            sector="FINANCIALS",
            rating="BBB",
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=coupon,
            frequency=freq,
            day_count=dc,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        flows = generate_cash_flows(bond)
        clean = clean_price_from_yield(bond, ytm, settle, flows)
        ytm_rt = yield_to_maturity(bond, clean, settle, is_clean=True, cash_flows=flows)
        clean_rt = clean_price_from_yield(bond, ytm_rt, settle, flows)
        max_err = max(max_err, abs(clean_rt - clean))
    assert max_err < PRICE_ROUND_TRIP_TOL


def test_pull_to_par_and_coupon_date_par_identity() -> None:
    bond = Bond(
        isin="PAR01",
        issuer="CORP",
        sector="ENERGY",
        rating="BBB",
        issue_date=date(2022, 6, 15),
        maturity_date=date(2027, 6, 15),
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    assert clean_price_from_yield(bond, 0.05, date(2024, 6, 15)) == pytest.approx(100.0, abs=1e-12)
    assert accrued_interest(bond, date(2024, 6, 15)) == pytest.approx(0.0, abs=1e-12)

    # Pull to par on annual coupon dates at constant discount yield 0.08
    p_3y = clean_price_from_yield(bond, 0.08, date(2024, 6, 15))
    p_2y = clean_price_from_yield(bond, 0.08, date(2025, 6, 15))
    p_1y = clean_price_from_yield(bond, 0.08, date(2026, 6, 15))
    p_1m = clean_price_from_yield(bond, 0.08, date(2027, 5, 15))
    assert p_3y < p_2y < p_1y < p_1m < 100.0


def test_valuer_ordering_alpha_nesting_and_robustness_edge_cases() -> None:
    ds = simulate_market(SimulatorConfig(seed=55, n_bonds=250, n_issuers=25, n_days=120))
    valuer = Valuer(alpha=0.10, seed=55, n_estimators=80).fit(
        ds.trades,
        ds.bonds,
        ds.curves,
        train_end_date=ds.train_end_date,
        cal_start_date=ds.cal_start_date,
        cal_end_date=ds.cal_end_date,
    )
    as_of = ds.business_days[-1]
    sample_bond = next(iter(ds.bonds.values()))

    v20 = valuer.value(sample_bond, as_of, alpha=0.20)
    v10 = valuer.value(sample_bond, as_of, alpha=0.10)
    v05 = valuer.value(sample_bond, as_of, alpha=0.05)

    for v in (v20, v10, v05):
        assert v.price_lo <= v.price <= v.price_hi
        assert v.spread_lo_bps <= v.yield_spread_bps <= v.spread_hi_bps

    # Lower alpha => wider superset interval in both spread and price space
    assert v05.price_lo <= v10.price_lo <= v20.price_lo
    assert v20.price_hi <= v10.price_hi <= v05.price_hi

    # Robustness: NaN features, unknown category, zero-volume/unseen issuer -> LOW_CONFIDENCE
    weird_bond = Bond(
        isin="WEIRD01",
        issuer="UNSEEN_ISSUER_XYZ",
        sector="UNKNOWN_SECTOR",
        rating="CCC",
        issue_date=date(2023, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate=0.09,
        amount_outstanding=0.0,
    )
    v_weird = valuer.value(
        weird_bond,
        as_of,
        feature_overrides={"peer_comp_spread_bps": float("nan"), "ttm_years": float("nan")},
    )
    assert v_weird.confidence_flag == "LOW_CONFIDENCE"
    assert v_weird.price_lo <= v_weird.price <= v_weird.price_hi

    # Single-trade issuer & empty calibration group fit must never crash
    tiny_bond = Bond(
        isin="TINY01",
        issuer="SINGLE_ISS",
        sector="TECH",
        rating="AAA",
        issue_date=date(2023, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.04,
    )
    tiny_trade = Trade(
        trade_id="T1",
        isin="TINY01",
        trade_date=date(2024, 1, 5),
        settlement_date=date(2024, 1, 9),
        clean_price=99.5,
        volume=0.0,
    )
    tiny_valuer = Valuer(seed=1, n_estimators=20).fit(
        [tiny_trade], {"TINY01": tiny_bond}, ds.curves
    )
    v_tiny = tiny_valuer.value(tiny_bond, date(2024, 6, 3))
    assert v_tiny.price_lo <= v_tiny.price <= v_tiny.price_hi
    assert v_tiny.confidence_flag == "LOW_CONFIDENCE"


def test_typed_validation_errors() -> None:
    with pytest.raises(InvalidBondError):
        Bond(
            isin="NEG",
            issuer="I",
            sector="TECH",
            rating="A",
            issue_date=date(2023, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=-0.02,
        )
    with pytest.raises(UnsupportedConventionError):
        year_fraction(date(2023, 1, 1), date(2024, 1, 1), "30/365_BAD")
    with pytest.raises(SettlementError):
        b = Bond(
            isin="MAT",
            issuer="I",
            sector="TECH",
            rating="A",
            issue_date=date(2023, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon_rate=0.04,
            coupon_type=CouponType.BULLET,
        )
        clean_price_from_yield(b, 0.05, date(2025, 1, 15))
