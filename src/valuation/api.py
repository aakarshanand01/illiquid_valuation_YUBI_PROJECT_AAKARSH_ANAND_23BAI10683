"""Optional FastAPI HTTP service exposing POST /value and GET /health."""

from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from valuation.bond import Bond, CouponType
from valuation.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    ValuationError,
)
from valuation.valuer import Valuer


class ValueRequest(BaseModel):
    """JSON request schema for pricing an illiquid fixed-income instrument."""

    isin: str = Field(..., min_length=1)
    issuer: str = Field(..., min_length=1)
    sector: str = Field(..., min_length=1)
    rating: str = Field(..., min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(..., ge=0.0)
    face_value: float = Field(default=100.0, gt=0.0)
    frequency: int = Field(default=2)
    day_count: str = Field(default="30/360 US")
    business_day_convention: str = Field(default="MODIFIED_FOLLOWING")
    coupon_type: str = Field(default="BULLET")
    seniority: str = Field(default="SENIOR_UNSECURED")
    amount_outstanding: float = Field(default=300_000_000.0, ge=0.0)
    as_of: date
    alpha: float | None = Field(default=None, gt=0.0, lt=1.0)
    settle_days: int = Field(default=2, ge=0, le=3)


class ValueResponse(BaseModel):
    """JSON response schema mirroring `Valuation`."""

    isin: str
    as_of: date
    settlement_date: date
    price: float
    price_lo: float
    price_hi: float
    yield_spread_bps: float
    spread_lo_bps: float
    spread_hi_bps: float
    ytm: float
    rf_yield: float
    modified_duration: float
    convexity: float
    dv01: float
    alpha: float
    confidence_flag: str
    explanation: str


def create_app(valuer: Valuer | None = None) -> FastAPI:
    """Construct a FastAPI instance backed by the provided or empty `Valuer`."""
    app_instance = FastAPI(
        title="Illiquid Fixed-Income Valuation & Uncertainty Engine",
        version="0.1.0",
    )
    active_valuer = valuer if valuer is not None else Valuer()

    @app_instance.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_ready": active_valuer.is_fitted_}

    @app_instance.post("/value", response_model=ValueResponse)
    def value_bond(req: ValueRequest) -> ValueResponse:
        try:
            try:
                freq = Frequency(req.frequency)
                dc = DayCount(req.day_count)
                bdc = BusinessDayConvention(req.business_day_convention)
                ctype = CouponType(req.coupon_type)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            bond = Bond(
                isin=req.isin,
                issuer=req.issuer,
                sector=req.sector,
                rating=req.rating,
                issue_date=req.issue_date,
                maturity_date=req.maturity_date,
                coupon_rate=req.coupon_rate,
                face_value=req.face_value,
                frequency=freq,
                day_count=dc,
                business_day_convention=bdc,
                coupon_type=ctype,
                seniority=req.seniority,
                amount_outstanding=req.amount_outstanding,
            )
            val = active_valuer.value(
                bond=bond,
                as_of=req.as_of,
                alpha=req.alpha,
                settle_days=req.settle_days,
            )
        except ValuationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return ValueResponse(
            isin=val.isin,
            as_of=val.as_of,
            settlement_date=val.settlement_date,
            price=val.price,
            price_lo=val.price_lo,
            price_hi=val.price_hi,
            yield_spread_bps=val.yield_spread_bps,
            spread_lo_bps=val.spread_lo_bps,
            spread_hi_bps=val.spread_hi_bps,
            ytm=val.ytm,
            rf_yield=val.rf_yield,
            modified_duration=val.modified_duration,
            convexity=val.convexity,
            dv01=val.dv01,
            alpha=val.alpha,
            confidence_flag=val.confidence_flag,
            explanation=val.explanation,
        )

    return app_instance


app = create_app()
