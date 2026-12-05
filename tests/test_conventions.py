"""Tests for day-count conventions, business-day adjustments, and settlement calendars."""

from __future__ import annotations

from datetime import date

import pytest

from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    HolidayCalendar,
    SettlementError,
    UnsupportedConventionError,
    adjust_date,
    parse_frequency,
    settlement_date,
    year_fraction,
)


def test_thirty_360_us_isda_and_feb_eom_cases() -> None:
    dc = DayCount.THIRTY_360_US
    # Standard full month
    assert year_fraction(date(2024, 1, 15), date(2024, 2, 15), dc) == pytest.approx(30.0 / 360.0)
    # 31st to 31st: d1=31->30, d2=31->30
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), dc) == pytest.approx(60.0 / 360.0)
    # Leap year Feb 29 EOM to Mar 31 -> d1=30, d2=30 -> 30/360
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), dc) == pytest.approx(30.0 / 360.0)
    # Both Feb EOM (leap Feb 29 to non-leap Feb 28) -> 1.0 year
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), dc) == pytest.approx(1.0)
    # Non-leap Feb 28 EOM to Mar 15 -> d1=30, so (30 + (15 - 30))/360 = 15/360
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 15), dc) == pytest.approx(15.0 / 360.0)


def test_thirty_e_360_rules() -> None:
    dc = DayCount.THIRTY_E_360
    # Feb 28 does NOT adjust in 30E/360
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), dc) == pytest.approx(32.0 / 360.0)
    # 31st always becomes 30 independently
    assert year_fraction(date(2024, 1, 30), date(2024, 3, 31), dc) == pytest.approx(60.0 / 360.0)


def test_act_360_and_act_365f() -> None:
    d1 = date(2024, 1, 1)
    d2 = date(2024, 7, 1)  # 182 days in leap year 2024
    assert year_fraction(d1, d2, DayCount.ACT_360) == pytest.approx(182.0 / 360.0)
    assert year_fraction(d1, d2, DayCount.ACT_365F) == pytest.approx(182.0 / 365.0)


def test_act_act_isda_across_year_boundaries() -> None:
    dc = DayCount.ACT_ACT_ISDA
    # 2023 (365 days): Dec 30, Dec 31 = 2 days. 2024 (366 days): Jan 1 = 1 day.
    yf = year_fraction(date(2023, 12, 30), date(2024, 1, 2), dc)
    assert yf == pytest.approx(2.0 / 365.0 + 1.0 / 366.0)

    # Full leap year 2024
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), dc) == pytest.approx(1.0)
    # Multi-year span crossing 2023 -> 2024 -> 2025
    yf_multi = year_fraction(date(2023, 7, 1), date(2025, 7, 1), DayCount.ACT_ACT_ISDA)
    expected = 184.0 / 365.0 + 366.0 / 366.0 + 181.0 / 365.0
    assert yf_multi == pytest.approx(expected)


def test_business_day_adjustments_and_settlement() -> None:
    cal = HolidayCalendar(holidays=frozenset({date(2025, 1, 1), date(2025, 5, 30)}))
    # Saturday 2025-05-31 -> FOLLOWING moves to June 2; MODIFIED_FOLLOWING moves back to May 29
    # because May 30 is a holiday!
    sat_eom = date(2025, 5, 31)
    assert adjust_date(sat_eom, BusinessDayConvention.UNADJUSTED, cal) == sat_eom
    assert adjust_date(sat_eom, BusinessDayConvention.FOLLOWING, cal) == date(2025, 6, 2)
    assert adjust_date(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2025, 5, 29)

    # Settlement T+1 and T+2 over weekend
    fri = date(2025, 1, 3)
    assert settlement_date(fri, settle_days=1, holiday_calendar=cal) == date(2025, 1, 6)
    assert settlement_date(fri, settle_days=2, holiday_calendar=cal) == date(2025, 1, 7)


def test_invalid_conventions_and_dates_raise_typed_errors() -> None:
    with pytest.raises(UnsupportedConventionError):
        year_fraction(date(2024, 1, 1), date(2024, 6, 1), "ACT/999")
    with pytest.raises(UnsupportedConventionError):
        parse_frequency(12)
    with pytest.raises(SettlementError):
        year_fraction(date(2024, 6, 1), date(2024, 1, 1), DayCount.ACT_365F)
    with pytest.raises(SettlementError):
        settlement_date(date(2024, 6, 3), settle_days=5)
    assert Frequency.SEMI_ANNUAL == 2
