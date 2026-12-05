"""Tests for optional FastAPI endpoints (/health and /value)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from valuation.api import create_app
from valuation.synthetic import SimulatorConfig, simulate_market
from valuation.valuer import Valuer


def test_fastapi_health_and_value() -> None:
    ds = simulate_market(SimulatorConfig(seed=12, n_bonds=120, n_issuers=15, n_days=80))
    valuer = Valuer(alpha=0.10, seed=12, n_estimators=50).fit(
        ds.trades,
        ds.bonds,
        ds.curves,
        train_end_date=ds.train_end_date,
        cal_start_date=ds.cal_start_date,
        cal_end_date=ds.cal_end_date,
    )
    app = create_app(valuer)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_ready"] is True

    bond = next(iter(ds.bonds.values()))
    resp = client.post(
        "/value",
        json={
            "isin": bond.isin,
            "issuer": bond.issuer,
            "sector": bond.sector,
            "rating": bond.rating,
            "issue_date": bond.issue_date.isoformat(),
            "maturity_date": bond.maturity_date.isoformat(),
            "coupon_rate": bond.coupon_rate,
            "face_value": bond.face_value,
            "frequency": int(bond.frequency),
            "day_count": bond.day_count.value,
            "business_day_convention": bond.business_day_convention.value,
            "coupon_type": bond.coupon_type.value,
            "seniority": bond.seniority,
            "amount_outstanding": bond.amount_outstanding,
            "as_of": ds.business_days[-1].isoformat(),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["price_lo"] <= body["price"] <= body["price_hi"]
    assert body["confidence_flag"] in {"OK", "LOW_CONFIDENCE"}

    bad_resp = client.post(
        "/value",
        json={
            "isin": bond.isin,
            "issuer": bond.issuer,
            "sector": bond.sector,
            "rating": bond.rating,
            "issue_date": bond.issue_date.isoformat(),
            "maturity_date": bond.maturity_date.isoformat(),
            "coupon_rate": bond.coupon_rate,
            "day_count": "BAD_CONVENTION",
            "as_of": ds.business_days[-1].isoformat(),
        },
    )
    assert bad_resp.status_code == 400
