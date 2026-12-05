"""Day-count conventions, coupon frequencies, business-day adjustments, and calendars.

All functions in this module are pure and operate without mutable global state.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from enum import IntEnum, StrEnum


class ValuationError(ValueError):
    """Base typed exception for all bond math and valuation input/solver errors."""


class UnsupportedConventionError(ValuationError):
    """Raised when an unsupported day-count, frequency, or business-day rule is supplied."""


class InvalidBondError(ValuationError):
    """Raised when a bond specification violates structural or economic invariants."""


class SettlementError(ValuationError):
    """Raised when settlement date is invalid relative to bond dates (e.g. after maturity)."""


class PricingConvergenceError(ValuationError):
    """Raised when YTM or curve root finding fails or target price is unattainable."""


class DayCount(StrEnum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"


class Frequency(IntEnum):
    """Coupon payment or compounding frequency per year."""

    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4


class BusinessDayConvention(StrEnum):
    """Business-day roll conventions for payment and settlement dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar defined by a set of holiday dates.

    Weekends (Saturday=5, Sunday=6) are always treated as non-business days.
    """

    holidays: frozenset[date] = frozenset()
    name: str = "WEEKEND_ONLY"

    def is_business_day(self, d: date) -> bool:
        """Return True iff `d` is a weekday and not in `self.holidays`."""
        return d.weekday() < 5 and d not in self.holidays


def _last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day of `(year, month)`."""
    return calendar.monthrange(year, month)[1]


def _is_last_day_of_february(d: date) -> bool:
    """Return True if `d` is Feb 28 (non-leap) or Feb 29 (leap)."""
    return d.month == 2 and d.day == _last_day_of_month(d.year, 2)


def _parse_day_count(day_count: DayCount | str) -> DayCount:
    """Normalize a string or enum into `DayCount`, raising `UnsupportedConventionError`."""
    if isinstance(day_count, DayCount):
        return day_count
    aliases: dict[str, DayCount] = {
        "30/360 US": DayCount.THIRTY_360_US,
        "30/360": DayCount.THIRTY_360_US,
        "30U/360": DayCount.THIRTY_360_US,
        "30E/360": DayCount.THIRTY_E_360,
        "ACT/360": DayCount.ACT_360,
        "ACT/365F": DayCount.ACT_365F,
        "ACT/365": DayCount.ACT_365F,
        "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA,
        "ACT/ACT": DayCount.ACT_ACT_ISDA,
    }
    key = day_count.strip().upper()
    for k, v in aliases.items():
        if k.upper() == key:
            return v
    raise UnsupportedConventionError(f"Unsupported day-count convention: {day_count!r}")


def _parse_business_day_convention(
    convention: BusinessDayConvention | str,
) -> BusinessDayConvention:
    """Normalize a string or enum into `BusinessDayConvention`."""
    if isinstance(convention, BusinessDayConvention):
        return convention
    key = convention.strip().upper().replace(" ", "_")
    try:
        return BusinessDayConvention(key)
    except ValueError as exc:
        raise UnsupportedConventionError(
            f"Unsupported business-day convention: {convention!r}"
        ) from exc


def parse_frequency(frequency: Frequency | int) -> Frequency:
    """Validate and convert an integer or enum to `Frequency`."""
    if isinstance(frequency, Frequency):
        return frequency
    try:
        return Frequency(int(frequency))
    except (ValueError, TypeError) as exc:
        raise UnsupportedConventionError(
            f"Unsupported coupon frequency: {frequency!r}"
        ) from exc


def year_fraction(start: date, end: date, day_count: DayCount | str) -> float:
    """Compute the year fraction from `start` to `end` under `day_count`.

    Formulas:
    - 30/360 US (SIA/NASD Bond Basis with Feb EOM):
      1. If `start` is last day of Feb and `end` is last day of Feb, `d2 = 30`.
      2. If `start` is last day of Feb, `d1 = 30`.
      3. If `d2 == 31` and `d1 in {30, 31}`, `d2 = 30`.
      4. If `d1 == 31`, `d1 = 30`.
      `yf = (360*(y2-y1) + 30*(m2-m1) + (d2-d1)) / 360`.
    - 30E/360 (Eurobond Basis):
      `d1 = min(d1, 30)`, `d2 = min(d2, 30)`, same 360 denominator.
    - ACT/360: `(end - start).days / 360.0`.
    - ACT/365F: `(end - start).days / 365.0`.
    - ACT/ACT ISDA: sum over each calendar year `y` overlapped by `[start, end)` of
      `days_in_y / (366.0 if isleap(y) else 365.0)`.
    """
    dc = _parse_day_count(day_count)
    if end < start:
        raise SettlementError(f"End date {end} precedes start date {start}")
    if end == start:
        return 0.0

    if dc == DayCount.THIRTY_360_US:
        d1 = start.day
        d2 = end.day
        if _is_last_day_of_february(start) and _is_last_day_of_february(end):
            d2 = 30
        if _is_last_day_of_february(start):
            d1 = 30
        if d2 == 31 and d1 in (30, 31):
            d2 = 30
        if d1 == 31:
            d1 = 30
        days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return float(days) / 360.0

    if dc == DayCount.THIRTY_E_360:
        d1 = 30 if start.day == 31 else start.day
        d2 = 30 if end.day == 31 else end.day
        days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return float(days) / 360.0

    if dc == DayCount.ACT_360:
        return float((end - start).days) / 360.0

    if dc == DayCount.ACT_365F:
        return float((end - start).days) / 365.0

    if dc == DayCount.ACT_ACT_ISDA:
        total = 0.0
        for year in range(start.year, end.year + 1):
            yr_start = date(year, 1, 1)
            yr_end = date(year + 1, 1, 1)
            seg_start = max(start, yr_start)
            seg_end = min(end, yr_end)
            if seg_end > seg_start:
                denom = 366.0 if calendar.isleap(year) else 365.0
                total += float((seg_end - seg_start).days) / denom
        return total

    raise UnsupportedConventionError(f"Unsupported day-count convention: {dc!r}")


def adjust_date(
    d: date,
    convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    holiday_calendar: HolidayCalendar | None = None,
) -> date:
    """Adjust `d` according to `convention` and `holiday_calendar`.

    - UNADJUSTED: returns `d`.
    - FOLLOWING: advances forward to the next business day.
    - MODIFIED_FOLLOWING: advances forward unless doing so crosses a month boundary,
      in which case rolls backward to the preceding business day.
    """
    conv = _parse_business_day_convention(convention)
    cal = holiday_calendar if holiday_calendar is not None else HolidayCalendar()
    if conv == BusinessDayConvention.UNADJUSTED or cal.is_business_day(d):
        return d

    fwd = d
    while not cal.is_business_day(fwd):
        fwd += timedelta(days=1)

    if conv == BusinessDayConvention.FOLLOWING:
        return fwd

    if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
        if fwd.month == d.month:
            return fwd
        bwd = d
        while not cal.is_business_day(bwd):
            bwd -= timedelta(days=1)
        return bwd

    raise UnsupportedConventionError(f"Unsupported business-day convention: {conv!r}")


def add_business_days(
    d: date,
    n_days: int,
    holiday_calendar: HolidayCalendar | None = None,
) -> date:
    """Add `n_days` business days (`n_days >= 0` or `< 0`) to `d`."""
    cal = holiday_calendar if holiday_calendar is not None else HolidayCalendar()
    if n_days == 0:
        return d
    step = 1 if n_days > 0 else -1
    remaining = abs(n_days)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if cal.is_business_day(cur):
            remaining -= 1
    return cur


def settlement_date(
    trade_date: date,
    settle_days: int = 2,
    holiday_calendar: HolidayCalendar | None = None,
) -> date:
    """Compute T+1 or T+2 settlement date from `trade_date`."""
    if settle_days not in (0, 1, 2, 3):
        raise SettlementError(f"Unsupported settlement lag T+{settle_days}")
    return add_business_days(trade_date, settle_days, holiday_calendar)


def subtract_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Subtract `months` calendar months from `d`, clamping to month end."""
    total_months = d.year * 12 + (d.month - 1) - months
    new_year, zero_month = divmod(total_months, 12)
    new_month = zero_month + 1
    max_day = _last_day_of_month(new_year, new_month)
    if preserve_eom and d.day == _last_day_of_month(d.year, d.month):
        new_day = max_day
    else:
        new_day = min(d.day, max_day)
    return date(new_year, new_month, new_day)
