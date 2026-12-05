"""Bond data model and deterministic cash-flow schedule generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    HolidayCalendar,
    InvalidBondError,
    UnsupportedConventionError,
    adjust_date,
    parse_frequency,
    subtract_months,
    year_fraction,
)


class CouponType(StrEnum):
    """Supported bond coupon/principal structures."""

    ZERO = "ZERO"
    BULLET = "BULLET"
    AMORTIZING = "AMORTIZING"
    STEP_UP = "STEP_UP"


@dataclass(frozen=True)
class CashFlow:
    """A single scheduled bond cash flow.

    Attributes:
        accrual_start: Unadjusted start date of the accrual period.
        accrual_end: Unadjusted end date of the accrual period.
        payment_date: Business-day adjusted cash-flow payment date.
        coupon_amount: Coupon cash flow paid on `payment_date`.
        principal_amount: Principal redemption paid on `payment_date`.
        outstanding_principal: Principal balance during the accrual period.
        coupon_rate: Annualized coupon rate active during this period.
        is_stub: True when the accrual period is shorter/irregular vs standard period.
    """

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: float
    principal_amount: float
    outstanding_principal: float
    coupon_rate: float
    is_stub: bool = False

    @property
    def total_amount(self) -> float:
        """Total cash flow (coupon + principal)."""
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True)
class Bond:
    """Immutable fixed-income instrument specification with structural validation."""

    isin: str
    issuer: str
    sector: str
    rating: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    face_value: float = 100.0
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCount = DayCount.THIRTY_360_US
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    coupon_type: CouponType = CouponType.BULLET
    seniority: str = "SENIOR_UNSECURED"
    amount_outstanding: float = 500_000_000.0
    first_coupon_date: date | None = None
    step_schedule: tuple[tuple[date, float], ...] = ()
    amortization_schedule: tuple[tuple[date, float], ...] = ()
    calendar: HolidayCalendar = HolidayCalendar()

    def __post_init__(self) -> None:
        if not self.isin.strip():
            raise InvalidBondError("Bond ISIN must be non-empty")
        if self.maturity_date <= self.issue_date:
            raise InvalidBondError(
                f"Maturity {self.maturity_date} must be after issue_date {self.issue_date}"
            )
        if self.coupon_rate < 0.0:
            raise InvalidBondError(f"Negative coupon_rate {self.coupon_rate} is invalid")
        if self.face_value <= 0.0:
            raise InvalidBondError(f"face_value must be positive, got {self.face_value}")
        if self.amount_outstanding < 0.0:
            raise InvalidBondError(
                f"amount_outstanding must be non-negative, got {self.amount_outstanding}"
            )
        if not isinstance(self.day_count, DayCount):
            raise UnsupportedConventionError(f"Unsupported day_count: {self.day_count!r}")
        if not isinstance(self.business_day_convention, BusinessDayConvention):
            raise UnsupportedConventionError(
                f"Unsupported business_day_convention: {self.business_day_convention!r}"
            )
        parse_frequency(self.frequency)

        if self.coupon_type == CouponType.ZERO and self.coupon_rate != 0.0:
            raise InvalidBondError("ZERO coupon bond must have coupon_rate == 0.0")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise InvalidBondError(
                "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date"
            )
        for eff_date, rate in self.step_schedule:
            if rate < 0.0:
                raise InvalidBondError(f"Negative step coupon rate {rate} on {eff_date}")
        if self.amortization_schedule:
            total_prin = sum(amt for _, amt in self.amortization_schedule)
            if any(amt < 0.0 for _, amt in self.amortization_schedule):
                raise InvalidBondError("Amortization principal amounts must be non-negative")
            if abs(total_prin - self.face_value) > 1e-6:
                raise InvalidBondError(
                    f"Amortization principal {total_prin} must sum to face_value {self.face_value}"
                )


def _unadjusted_coupon_dates(bond: Bond) -> list[date]:
    """Roll backward from `maturity_date` to produce unadjusted coupon payment dates."""
    months_per_period = 12 // int(bond.frequency)
    cutoff = bond.first_coupon_date if bond.first_coupon_date is not None else bond.issue_date
    dates: list[date] = []
    idx = 0
    while True:
        d = subtract_months(bond.maturity_date, idx * months_per_period, preserve_eom=True)
        if d <= cutoff:
            break
        dates.append(d)
        idx += 1
    if bond.first_coupon_date is not None:
        dates.append(bond.first_coupon_date)
    dates.reverse()
    return dates


def _coupon_rate_for_period(bond: Bond, accrual_start: date) -> float:
    """Resolve the active coupon rate for a period starting at `accrual_start`."""
    if bond.coupon_type != CouponType.STEP_UP or not bond.step_schedule:
        return bond.coupon_rate
    active = bond.coupon_rate
    for eff_date, rate in sorted(bond.step_schedule, key=lambda x: x[0]):
        if accrual_start >= eff_date:
            active = rate
    return active


def generate_cash_flows(bond: Bond) -> tuple[CashFlow, ...]:
    """Generate the complete deterministic cash-flow schedule for `bond`.

    Convention:
    - Regular coupon cash flows pay `outstanding_principal * rate / frequency`.
    - Stub first periods (when `first_coupon_date` or backward roll gives an irregular
      first period whose length differs from a standard period) pay
      `outstanding_principal * rate * year_fraction(accrual_start, accrual_end, day_count)`.
    - For `AMORTIZING` bonds without an explicit `amortization_schedule`, principal
      redeems in equal installments across all scheduled payment dates.
    """
    if bond.coupon_type == CouponType.ZERO:
        pay_date = adjust_date(bond.maturity_date, bond.business_day_convention, bond.calendar)
        return (
            CashFlow(
                accrual_start=bond.issue_date,
                accrual_end=bond.maturity_date,
                payment_date=pay_date,
                coupon_amount=0.0,
                principal_amount=bond.face_value,
                outstanding_principal=bond.face_value,
                coupon_rate=0.0,
                is_stub=False,
            ),
        )

    unadj_dates = _unadjusted_coupon_dates(bond)
    if not unadj_dates:
        unadj_dates = [bond.maturity_date]

    months_per_period = 12 // int(bond.frequency)
    n_periods = len(unadj_dates)

    # Determine principal payments per period
    if bond.coupon_type == CouponType.AMORTIZING:
        if bond.amortization_schedule:
            sched_map: dict[date, float] = {}
            for p_date, p_amt in bond.amortization_schedule:
                sched_map[p_date] = sched_map.get(p_date, 0.0) + p_amt
            principal_payments = [sched_map.get(d, 0.0) for d in unadj_dates]
            unmatched = sum(principal_payments)
            if abs(unmatched - bond.face_value) > 1e-6:
                raise InvalidBondError(
                    "Amortization schedule dates do not align with bond coupon dates"
                )
        else:
            equal_prin = bond.face_value / n_periods
            principal_payments = [equal_prin] * (n_periods - 1)
            principal_payments.append(bond.face_value - sum(principal_payments))
    else:
        principal_payments = [0.0] * (n_periods - 1) + [bond.face_value]

    cash_flows: list[CashFlow] = []
    outstanding = bond.face_value
    prev_date = bond.issue_date

    for i, acc_end in enumerate(unadj_dates):
        expected_prev = subtract_months(acc_end, months_per_period, preserve_eom=True)
        is_stub = i == 0 and prev_date != expected_prev
        rate = _coupon_rate_for_period(bond, prev_date)
        if is_stub:
            yf = year_fraction(prev_date, acc_end, bond.day_count)
            cpn_amt = outstanding * rate * yf
        else:
            cpn_amt = outstanding * rate / float(int(bond.frequency))

        prin_amt = principal_payments[i]
        pay_date = adjust_date(acc_end, bond.business_day_convention, bond.calendar)
        cash_flows.append(
            CashFlow(
                accrual_start=prev_date,
                accrual_end=acc_end,
                payment_date=pay_date,
                coupon_amount=cpn_amt,
                principal_amount=prin_amt,
                outstanding_principal=outstanding,
                coupon_rate=rate,
                is_stub=is_stub,
            )
        )
        outstanding = max(0.0, outstanding - prin_amt)
        prev_date = acc_end

    return tuple(cash_flows)
