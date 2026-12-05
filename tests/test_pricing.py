"""Tests for bond pricing, YTM root solve, accrued interest, duration, convexity, and DV01."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from valuation.bond import Bond, CouponType
from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    PricingConvergenceError,
    SettlementError,
)
from valuation.pricing import (
    PRICE_ROUND_TRIP_TOL,
    accrued_interest,
    clean_price_from_yield,
    convexity,
    dirty_price_from_yield,
    dv01,
    macaulay_duration,
    modified_duration,
    round_price,
    yield_to_maturity,
)


def _sample_bullet() -> Bond:
    return Bond(
        isin="BULLET01",
        issuer="CORP_A",
        sector="INDUSTRIALS",
        rating="A",
        issue_date=date(2023, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=0.06,
        face_value=100.0,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )


def test_par_pricing_on_coupon_date() -> None:
    bond = _sample_bullet()
    cpn_date = date(2025, 1, 15)
    assert accrued_interest(bond, cpn_date) == pytest.approx(0.0)
    clean = clean_price_from_yield(bond, 0.06, cpn_date)
    dirty = dirty_price_from_yield(bond, 0.06, cpn_date)
    assert clean == pytest.approx(100.0, abs=1e-12)
    assert dirty == pytest.approx(100.0, abs=1e-12)


def test_textbook_dirty_clean_and_ytm_roundtrip() -> None:
    bond = _sample_bullet()
    settle = date(2025, 4, 15)  # Halfway through Jan-Jul coupon period (90/180 days)
    acc = accrued_interest(bond, settle)
    assert acc == pytest.approx(1.5, abs=1e-12)

    ytm_true = 0.0725
    clean = clean_price_from_yield(bond, ytm_true, settle)
    dirty = dirty_price_from_yield(bond, ytm_true, settle)
    assert dirty - clean == pytest.approx(acc, abs=1e-12)

    ytm_solved = yield_to_maturity(bond, clean, settle, is_clean=True)
    assert ytm_solved == pytest.approx(ytm_true, abs=1e-11)
    assert abs(clean_price_from_yield(bond, ytm_solved, settle) - clean) < PRICE_ROUND_TRIP_TOL


def test_zero_coupon_analytical_price_and_duration() -> None:
    bond = Bond(
        isin="ZCB01",
        issuer="GOVT",
        sector="SOVEREIGN",
        rating="AAA",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        coupon_rate=0.0,
        frequency=Frequency.ANNUAL,
        day_count=DayCount.ACT_365F,
        coupon_type=CouponType.ZERO,
    )
    settle = date(2024, 1, 1)
    y = 0.05
    t = 1827.0 / 365.0  # includes 2024 and 2028 leap days
    expected_p = 100.0 / ((1.0 + y) ** t)
    assert clean_price_from_yield(bond, y, settle) == pytest.approx(expected_p, abs=1e-10)
    assert macaulay_duration(bond, y, settle) == pytest.approx(t, abs=1e-10)
    assert modified_duration(bond, y, settle) == pytest.approx(t / (1.0 + y), abs=1e-10)


def test_sensitivities_against_finite_differences() -> None:
    bond = _sample_bullet()
    settle = date(2025, 3, 1)
    y = 0.055
    dy = 1e-5
    p0 = dirty_price_from_yield(bond, y, settle)
    p_up = dirty_price_from_yield(bond, y + dy, settle)
    p_dn = dirty_price_from_yield(bond, y - dy, settle)

    fd_mod_dur = -(p_up - p_dn) / (2.0 * dy * p0)
    fd_conv = (p_up - 2.0 * p0 + p_dn) / (dy * dy * p0)
    fd_dv01 = -(p_up - p_dn) / (2.0 * dy) * 1e-4

    assert modified_duration(bond, y, settle) == pytest.approx(fd_mod_dur, rel=1e-6)
    assert convexity(bond, y, settle) == pytest.approx(fd_conv, rel=1e-5)
    assert dv01(bond, y, settle) == pytest.approx(fd_dv01, rel=1e-6)


def test_last_coupon_period_and_matured_edge_cases() -> None:
    bond = _sample_bullet()
    # Last coupon period: 30 days before maturity
    late_settle = date(2027, 12, 15)
    p_late = clean_price_from_yield(bond, 0.08, late_settle)
    assert 99.0 < p_late < 100.0  # pulling to par from discount
    assert yield_to_maturity(bond, p_late, late_settle) == pytest.approx(0.08, abs=1e-11)

    # Exactly on maturity date
    mat = bond.maturity_date
    assert clean_price_from_yield(bond, 0.08, mat) == pytest.approx(100.0)
    assert accrued_interest(bond, mat) == 0.0
    assert modified_duration(bond, 0.08, mat) == 0.0

    # After maturity raises SettlementError
    with pytest.raises(SettlementError):
        clean_price_from_yield(bond, 0.05, date(2028, 1, 16))

    # Non-positive dirty price raises PricingConvergenceError
    with pytest.raises(PricingConvergenceError):
        yield_to_maturity(bond, -10.0, date(2025, 1, 15), is_clean=False)


def test_decimal_boundary_rounding() -> None:
    assert round_price(101.2345678, 4) == Decimal("101.2346")
