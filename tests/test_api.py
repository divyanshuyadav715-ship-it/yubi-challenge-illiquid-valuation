"""API integration and concurrency tests for FastAPI inference service."""

import asyncio
from typing import Dict

from fastapi.testclient import TestClient
import httpx
import pytest

from src.serving.app import app
from src.serving.cache import build_cache_backend


def _sample_bond_payload(instrument_id: str = "TEST_001", **overrides) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "instrument_id": instrument_id,
        "face_value": 100.0,
        "coupon_rate": 0.065,
        "coupon_freq": 2,
        "years_to_maturity": 5.5,
        "credit_rating_notch": 10,
        "sector": "Industrials",
        "issue_size_mm": 180.0,
        "days_since_last_trade": 42,
        "bid_ask_proxy_bps": 55.0,
        "liquidity_tier": "LOW",
        "comparable_liquid_spread_bps": 195.0,
        "comparable_distance": 0.9,
        "market_volatility_regime": 1.15,
    }
    payload.update(overrides)
    return payload


def test_health_metrics_and_single_valuation_with_cache_hit() -> None:
    with TestClient(app) as client:
        resp_root = client.get("/", follow_redirects=False)
        assert resp_root.status_code in (302, 307)
        assert resp_root.headers["location"] == "/docs"

        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        health_data = resp_health.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["cache_backend_type"] == "in_memory"

        bond1 = _sample_bond_payload("BOND_ALPHA")
        r1 = client.post("/v1/valuate", json=bond1)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["instrument_id"] == "BOND_ALPHA"
        assert d1["price_lower"] <= d1["clean_price"] <= d1["price_upper"]
        assert d1["spread_lower_bps"] <= d1["predicted_spread_bps"] <= d1["spread_upper_bps"]

        # Second call with identical terms (even different instrument_id) must hit cache and keep new ID
        bond2 = _sample_bond_payload("BOND_BETA")
        r2 = client.post("/v1/valuate", json=bond2)
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["instrument_id"] == "BOND_BETA"
        assert d2["clean_price"] == pytest.approx(d1["clean_price"], abs=1e-9)

        metrics = client.get("/v1/metrics").json()
        assert metrics["total_requests"] >= 2
        assert metrics["cache_hits"] >= 1
        assert "mondrian_quantiles_bps" in metrics["calibration_summary"]


def test_batch_endpoint_and_validation_422_errors() -> None:
    with TestClient(app) as client:
        batch_payload = [
            _sample_bond_payload(f"BATCH_{i}", credit_rating_notch=(i % 20) + 1)
            for i in range(15)
        ]
        r_batch = client.post("/v1/valuate/batch", json=batch_payload)
        assert r_batch.status_code == 200
        items = r_batch.json()
        assert len(items) == 15
        for idx, item in enumerate(items):
            assert item["instrument_id"] == f"BATCH_{idx}"
            assert item["price_lower"] <= item["clean_price"] <= item["price_upper"]

        # Negative maturity -> 422
        bad_maturity = _sample_bond_payload("BAD_1", years_to_maturity=-1.5)
        assert client.post("/v1/valuate", json=bad_maturity).status_code == 422

        # Zero face value -> 422
        bad_face = _sample_bond_payload("BAD_2", face_value=0.0)
        assert client.post("/v1/valuate", json=bad_face).status_code == 422

        # Empty batch -> 422
        assert client.post("/v1/valuate/batch", json=[]).status_code == 422

        # NaN string / non-finite numeric -> 422
        raw_nan = '{"instrument_id":"BAD_NAN","face_value":100.0,"coupon_rate":0.05,"coupon_freq":2,"years_to_maturity":NaN,"credit_rating_notch":5,"sector":"Tech","issue_size_mm":200.0,"days_since_last_trade":5,"bid_ask_proxy_bps":10.0,"liquidity_tier":"HIGH","comparable_liquid_spread_bps":80.0,"comparable_distance":0.2,"market_volatility_regime":1.0}'
        r_nan = client.post("/v1/valuate", content=raw_nan, headers={"Content-Type": "application/json"})
        assert r_nan.status_code == 422


def test_50_concurrent_async_requests_no_id_cross_contamination() -> None:
    async def _run_concurrent() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                payloads = [
                    _sample_bond_payload(
                        instrument_id=f"CONC_{i:03d}",
                        credit_rating_notch=(i % 18) + 2,
                        days_since_last_trade=i * 3 + 1,
                        liquidity_tier=["HIGH", "MEDIUM", "LOW", "DISTRESSED"][i % 4],
                    )
                    for i in range(50)
                ]
                responses = await asyncio.gather(
                    *(ac.post("/v1/valuate", json=p) for p in payloads)
                )
                assert all(r.status_code == 200 for r in responses)
                for p, r in zip(payloads, responses):
                    data = r.json()
                    assert data["instrument_id"] == p["instrument_id"]
                    assert data["liquidity_tier"] == p["liquidity_tier"]
                    assert 0 < data["price_lower"] <= data["clean_price"] <= data["price_upper"]

    asyncio.run(_run_concurrent())


def test_unreachable_redis_falls_back_to_in_memory_cache() -> None:
    backend = build_cache_backend(redis_url="redis://127.0.0.1:6399/0", max_size=100)
    assert backend.backend_type == "in_memory"
    backend.set("k1", '{"a":1}', ttl_seconds=10)
    assert backend.get("k1") == '{"a":1}'
    backend.close()
