"""Tests for Bond validation and cash-flow schedule generation."""

from __future__ import annotations

from datetime import date

import pytest

from valuation.bond import Bond, CouponType, generate_cash_flows
from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    InvalidBondError,
)


def test_bullet_cash_flows_sum() -> None:
    bond = Bond(
        isin="TEST0001",
        issuer="ISSUER_A",
        sector="FINANCIALS",
        rating="A",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.06,
        face_value=100.0,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cash_flows(bond)
    assert len(flows) == 6
    assert sum(cf.principal_amount for cf in flows) == pytest.approx(100.0)
    assert sum(cf.coupon_amount for cf in flows) == pytest.approx(18.0)
    assert all(not cf.is_stub for cf in flows)


def test_zero_coupon_schedule() -> None:
    bond = Bond(
        isin="ZERO0001",
        issuer="ISSUER_Z",
        sector="SOVEREIGN",
        rating="AAA",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        coupon_rate=0.0,
        coupon_type=CouponType.ZERO,
    )
    flows = generate_cash_flows(bond)
    assert len(flows) == 1
    assert flows[0].coupon_amount == 0.0
    assert flows[0].principal_amount == pytest.approx(100.0)


def test_amortizing_schedule_principal_sums_to_face() -> None:
    bond = Bond(
        isin="AMORT001",
        issuer="ISSUER_B",
        sector="INDUSTRIALS",
        rating="BBB",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=0.08,
        face_value=100.0,
        frequency=Frequency.SEMI_ANNUAL,
        coupon_type=CouponType.AMORTIZING,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cash_flows(bond)
    assert len(flows) == 4
    assert sum(cf.principal_amount for cf in flows) == pytest.approx(100.0)
    # Coupons shrink as principal amortizes (100, 75, 50, 25) * 0.04
    expected_coupons = [4.0, 3.0, 2.0, 1.0]
    for cf, exp in zip(flows, expected_coupons, strict=True):
        assert cf.coupon_amount == pytest.approx(exp)


def test_step_up_coupon_schedule() -> None:
    bond = Bond(
        isin="STEP0001",
        issuer="ISSUER_C",
        sector="UTILITIES",
        rating="BB",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=0.04,
        frequency=Frequency.ANNUAL,
        coupon_type=CouponType.STEP_UP,
        step_schedule=((date(2025, 1, 15), 0.07),),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cash_flows(bond)
    assert len(flows) == 2
    assert flows[0].coupon_amount == pytest.approx(4.0)
    assert flows[1].coupon_amount == pytest.approx(7.0)


def test_short_first_coupon_stub_period() -> None:
    bond = Bond(
        isin="STUB0001",
        issuer="ISSUER_D",
        sector="TECH",
        rating="AA",
        issue_date=date(2024, 3, 1),
        maturity_date=date(2026, 1, 15),
        first_coupon_date=date(2024, 7, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    flows = generate_cash_flows(bond)
    assert len(flows) == 4
    assert flows[0].is_stub is True
    # 2024-03-01 to 2024-07-15 under 30/360 US = (4*30 + 14)/360 = 134/360
    assert flows[0].coupon_amount == pytest.approx(100.0 * 0.06 * (134.0 / 360.0))
    assert all(not cf.is_stub for cf in flows[1:])


def test_invalid_bond_raises_typed_errors() -> None:
    with pytest.raises(InvalidBondError):
        Bond(
            isin="BAD1",
            issuer="X",
            sector="TECH",
            rating="A",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=-0.01,
        )
    with pytest.raises(InvalidBondError):
        Bond(
            isin="BAD2",
            issuer="X",
            sector="TECH",
            rating="A",
            issue_date=date(2026, 1, 1),
            maturity_date=date(2024, 1, 1),
            coupon_rate=0.05,
        )
    with pytest.raises(InvalidBondError):
        Bond(
            isin="BAD3",
            issuer="X",
            sector="TECH",
            rating="A",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=0.05,
            coupon_type=CouponType.AMORTIZING,
            amortization_schedule=((date(2025, 1, 1), 50.0),),  # sums to 50 != 100
        )
