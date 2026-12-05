"""Pure float64 fixed-income pricing, YTM root solver, accrued interest, and risk sensitivities.

Tolerance: YTM -> price round-trip accurate to within 1e-9 (solver uses 1e-13).
`Decimal` is used only at the I/O boundary via `round_price`.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy.optimize import brentq

from valuation.bond import Bond, CashFlow, CouponType, generate_cash_flows
from valuation.conventions import (
    PricingConvergenceError,
    SettlementError,
    year_fraction,
)

PRICE_ROUND_TRIP_TOL = 1e-9


def round_price(value: float, decimals: int = 6) -> Decimal:
    """Round a float64 price at the I/O boundary using Decimal ROUND_HALF_UP."""
    quant = Decimal("10") ** (-decimals)
    return Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP)


def _validate_settlement(bond: Bond, settlement: date) -> None:
    """Validate `settlement` against bond issue and maturity dates."""
    if settlement < bond.issue_date:
        raise SettlementError(
            f"Settlement date {settlement} precedes issue date {bond.issue_date}"
        )
    if settlement > bond.maturity_date:
        raise SettlementError(
            f"Settlement date {settlement} is after maturity date {bond.maturity_date}"
        )


def _future_flows_and_times(
    bond: Bond,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(amounts, times_in_years, accrued)` for flows with `accrual_end > settlement`.

    Street-convention fractional period `w` in the active coupon period:
        `w = 1.0 - year_fraction(prev_cpn, settlement) / year_fraction(prev_cpn, next_cpn)`
    For period `k` (1-indexed among remaining periods), time in years is
        `t_k = (k - 1 + w) / frequency`.
    For zero-coupon bonds, `t = year_fraction(settlement, maturity_date, day_count)` (`accrued=0`).
    """
    _validate_settlement(bond, settlement)
    flows = cash_flows if cash_flows is not None else generate_cash_flows(bond)

    if settlement == bond.maturity_date:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), 0.0

    if bond.coupon_type == CouponType.ZERO:
        t = year_fraction(settlement, bond.maturity_date, bond.day_count)
        return (
            np.array([bond.face_value], dtype=np.float64),
            np.array([t], dtype=np.float64),
            0.0,
        )

    remaining = [cf for cf in flows if cf.accrual_end > settlement]
    if not remaining:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), 0.0

    cur = remaining[0]
    period_yf = year_fraction(cur.accrual_start, cur.accrual_end, bond.day_count)
    accrued_yf = year_fraction(cur.accrual_start, settlement, bond.day_count)
    frac = 0.0 if period_yf <= 0.0 else accrued_yf / period_yf
    accrued = cur.coupon_amount * frac

    m = float(int(bond.frequency))
    w = (period_yf - accrued_yf) * m if cur.is_stub else (1.0 - frac)
    k_indices = np.arange(len(remaining), dtype=np.float64)
    times_years = (k_indices + w) / m
    amounts = np.array([cf.total_amount for cf in remaining], dtype=np.float64)
    return amounts, times_years, float(accrued)


def accrued_interest(
    bond: Bond,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute accrued interest on `settlement`.

    Returns `0.0` on coupon dates (`settlement == accrual_start`) and for zero-coupon bonds.
    """
    _, _, accrued = _future_flows_and_times(bond, settlement, cash_flows)
    return accrued


def dirty_price_from_yield(
    bond: Bond,
    ytm: float,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute dirty price given annualized yield-to-maturity `ytm` (street compounding).

    Formula:
        `P_dirty = sum_i CF_i * (1 + ytm / m) ** (-t_i * m)`
    where `m = frequency` and `t_i` is time to cash flow `i` in years.
    """
    m = float(int(bond.frequency))
    if ytm <= -m:
        raise PricingConvergenceError(f"Yield {ytm} must exceed -{m} for valid discounting")
    amounts, times_years, _ = _future_flows_and_times(bond, settlement, cash_flows)
    if amounts.size == 0:
        return bond.face_value
    base = 1.0 + ytm / m
    exponents = -times_years * m
    dfs = np.power(base, exponents)
    return float(np.dot(amounts, dfs))


def clean_price_from_yield(
    bond: Bond,
    ytm: float,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute clean price (`dirty_price - accrued_interest`) from annualized `ytm`."""
    m = float(int(bond.frequency))
    if ytm <= -m:
        raise PricingConvergenceError(f"Yield {ytm} must exceed -{m} for valid discounting")
    amounts, times_years, acc = _future_flows_and_times(bond, settlement, cash_flows)
    if amounts.size == 0:
        return bond.face_value
    dfs = np.power(1.0 + ytm / m, -times_years * m)
    dirty = float(np.dot(amounts, dfs))
    return float(dirty - acc)


def yield_to_maturity(
    bond: Bond,
    price: float,
    settlement: date,
    is_clean: bool = True,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Solve for annualized YTM via Brent's method on the dirty price.

    Tolerance: `xtol=1e-13, rtol=1e-13` so `clean_price_from_yield(ytm)` matches
    `price` well within `1e-9`.
    """
    flows = cash_flows if cash_flows is not None else generate_cash_flows(bond)
    _validate_settlement(bond, settlement)
    if settlement == bond.maturity_date:
        return bond.coupon_rate

    acc = accrued_interest(bond, settlement, flows) if is_clean else 0.0
    target_dirty = float(price + acc)
    if target_dirty <= 0.0:
        raise PricingConvergenceError(f"Target dirty price must be positive, got {target_dirty}")

    amounts, times_years, _ = _future_flows_and_times(bond, settlement, flows)
    m = float(int(bond.frequency))

    def objective(y: float) -> float:
        base = 1.0 + y / m
        dfs = np.power(base, -times_years * m)
        return float(np.dot(amounts, dfs) - target_dirty)

    lo = max(-m * 0.9, -0.15)
    hi = 0.40
    while objective(lo) < 0.0:
        lo = max(-m + 1e-9, lo - 0.30 if lo > -m * 0.5 else -m + 0.1 * (lo + m))
        if lo <= -m + 1e-10:
            raise PricingConvergenceError("Unable to bracket lower YTM bound")
    while objective(hi) > 0.0:
        hi *= 2.0
        if hi > 100.0:
            raise PricingConvergenceError("Unable to bracket upper YTM bound")

    try:
        root = brentq(objective, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=200)
    except ValueError as exc:
        raise PricingConvergenceError("Brent root solver failed for YTM") from exc
    return float(root)


def macaulay_duration(
    bond: Bond,
    ytm: float,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute Macaulay duration in years: `sum(t_i * PV_i) / P_dirty`."""
    m = float(int(bond.frequency))
    if ytm <= -m:
        raise PricingConvergenceError(f"Yield {ytm} must exceed -{m}")
    amounts, times_years, _ = _future_flows_and_times(bond, settlement, cash_flows)
    if amounts.size == 0:
        return 0.0
    pvs = amounts * np.power(1.0 + ytm / m, -times_years * m)
    dirty = float(np.sum(pvs))
    if dirty <= 0.0:
        raise PricingConvergenceError("Dirty price must be positive for duration")
    return float(np.dot(times_years, pvs) / dirty)


def modified_duration(
    bond: Bond,
    ytm: float,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute modified duration in years: `D_Mac / (1 + ytm / frequency)`."""
    m = float(int(bond.frequency))
    mac = macaulay_duration(bond, ytm, settlement, cash_flows)
    return float(mac / (1.0 + ytm / m))


def convexity(
    bond: Bond,
    ytm: float,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute analytical convexity: `(1 / (P_dirty * (1+y/m)^2)) * sum(t_i*(t_i + 1/m) * PV_i)`."""
    m = float(int(bond.frequency))
    if ytm <= -m:
        raise PricingConvergenceError(f"Yield {ytm} must exceed -{m}")
    amounts, times_years, _ = _future_flows_and_times(bond, settlement, cash_flows)
    if amounts.size == 0:
        return 0.0
    base = 1.0 + ytm / m
    pvs = amounts * np.power(base, -times_years * m)
    dirty = float(np.sum(pvs))
    if dirty <= 0.0:
        raise PricingConvergenceError("Dirty price must be positive for convexity")
    weights = times_years * (times_years + 1.0 / m)
    return float(np.dot(weights, pvs) / (dirty * base * base))


def dv01(
    bond: Bond,
    ytm: float,
    settlement: date,
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute Dollar Value of 1 bp (0.0001 yield move): `D_Mod * P_dirty * 1e-4`."""
    flows = cash_flows if cash_flows is not None else generate_cash_flows(bond)
    dirty = dirty_price_from_yield(bond, ytm, settlement, flows)
    mod_dur = modified_duration(bond, ytm, settlement, flows)
    return float(mod_dur * dirty * 1e-4)
