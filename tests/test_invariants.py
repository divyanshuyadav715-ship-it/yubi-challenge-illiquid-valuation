"""Rigorous empirical proof of financial, conformal, adversarial, and concurrency invariants."""

import asyncio
import math
from typing import Dict, List

import httpx
import numpy as np
import pandas as pd
import pytest

from src.config import settings
from src.data.generator import generate_market_dataset, generate_stress_dataset
from src.domain.schemas import BondInstrument, LIQUIDITY_TIERS, SECTORS
from src.evaluation.metrics import evaluate_predictions
from src.models.cqr_engine import IlliquidValuationEngine, split_market_data
from src.serving.app import app

NUMERIC_RESULT_KEYS = (
    "predicted_spread_bps",
    "spread_lower_bps",
    "spread_upper_bps",
    "ytm_point",
    "ytm_lower",
    "ytm_upper",
    "clean_price",
    "price_lower",
    "price_upper",
    "modified_duration",
    "dv01",
    "uncertainty_width_bps",
    "confidence_level",
)


@pytest.fixture(scope="module")
def valuation_engine() -> IlliquidValuationEngine:
    if settings.model_path.exists():
        return IlliquidValuationEngine.load(settings.model_path)
    df, curve = generate_market_dataset(n_samples=settings.n_synthetic_bonds, seed=settings.random_seed)
    train_df, calib_df, _ = split_market_data(df, seed=settings.random_seed)
    engine = IlliquidValuationEngine(
        confidence_level=settings.default_confidence_level,
        min_group_samples=settings.min_mondrian_group_samples,
        random_seed=settings.random_seed,
        curve=curve,
    )
    engine.fit(train_df, calib_df)
    return engine


def _generate_random_and_ood_bonds(n: int = 1000, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "instrument_id": [f"INV_{i:04d}" for i in range(n)],
            "face_value": rng.choice([100.0, 1000.0, 50.0, 10000.0], size=n),
            "coupon_rate": rng.uniform(0.0, 0.25, size=n),
            "coupon_freq": rng.choice([1, 2, 4], size=n),
            "years_to_maturity": np.exp(rng.uniform(np.log(0.01), np.log(50.0), size=n)),
            "credit_rating_notch": rng.integers(1, 22, size=n),
            "sector": rng.choice(SECTORS, size=n),
            "issue_size_mm": np.exp(rng.uniform(np.log(1.0), np.log(10000.0), size=n)),
            "days_since_last_trade": rng.integers(0, 1001, size=n),
            "bid_ask_proxy_bps": rng.uniform(0.5, 600.0, size=n),
            "liquidity_tier": rng.choice(LIQUIDITY_TIERS, size=n),
            "comparable_liquid_spread_bps": rng.uniform(-50.0, 2500.0, size=n),
            "comparable_distance": rng.uniform(0.0, 12.0, size=n),
            "market_volatility_regime": rng.uniform(0.3, 5.0, size=n),
        }
    )


def test_structural_and_numerical_invariants_across_1000_ood_bonds(
    valuation_engine: IlliquidValuationEngine,
) -> None:
    df = _generate_random_and_ood_bonds(n=1000, seed=2026)
    preds = valuation_engine.predict_arrays(df)

    for key in NUMERIC_RESULT_KEYS:
        arr = preds[key]
        assert np.all(np.isfinite(arr)), f"Non-finite values found in {key}"

    assert np.all(preds["clean_price"] > 0.0)
    assert np.all(preds["price_lower"] > 0.0)
    assert np.all(preds["price_lower"] <= preds["clean_price"])
    assert np.all(preds["clean_price"] <= preds["price_upper"])

    assert np.all(preds["spread_lower_bps"] <= preds["predicted_spread_bps"])
    assert np.all(preds["predicted_spread_bps"] <= preds["spread_upper_bps"])
    assert np.all(preds["ytm_lower"] <= preds["ytm_point"])
    assert np.all(preds["ytm_point"] <= preds["ytm_upper"])


def test_credit_rating_monotonicity_invariant(
    valuation_engine: IlliquidValuationEngine,
) -> None:
    base_df, _ = generate_market_dataset(n_samples=60, seed=314)
    notches = [1, 9, 15, 19]  # AAA -> BBB -> B -> CCC
    stacked_rows: List[Dict[str, object]] = []
    for _, row in base_df.iterrows():
        base = row.to_dict()
        for notch in notches:
            cloned = dict(base)
            cloned["credit_rating_notch"] = notch
            stacked_rows.append(cloned)

    preds = valuation_engine.predict_arrays(stacked_rows)
    spreads = preds["predicted_spread_bps"].reshape(len(base_df), len(notches))
    prices = preds["clean_price"].reshape(len(base_df), len(notches))

    # Strict spread increase and strict price decrease as credit degrades
    assert np.all(np.diff(spreads, axis=1) > 0.0), "Credit degradation failed to strictly increase spread."
    assert np.all(np.diff(prices, axis=1) < 0.0), "Credit degradation failed to strictly decrease price."


def test_liquidity_tier_and_staleness_uncertainty_monotonicity(
    valuation_engine: IlliquidValuationEngine,
) -> None:
    base_df, _ = generate_market_dataset(n_samples=60, seed=271)

    # 1. Liquidity tiers: HIGH <= LOW <= DISTRESSED
    tier_order = ["HIGH", "LOW", "DISTRESSED"]
    tier_rows: List[Dict[str, object]] = []
    for _, row in base_df.iterrows():
        base = row.to_dict()
        for tier in tier_order:
            cloned = dict(base)
            cloned["liquidity_tier"] = tier
            tier_rows.append(cloned)

    tier_preds = valuation_engine.predict_arrays(tier_rows)
    tier_widths = tier_preds["uncertainty_width_bps"].reshape(len(base_df), len(tier_order))
    assert np.all(np.diff(tier_widths, axis=1) >= -1e-9), (
        "Worse liquidity tier produced narrower uncertainty interval."
    )

    # 2. Staleness: days_since_last_trade = 1 <= days_since_last_trade = 180
    stale_rows: List[Dict[str, object]] = []
    for _, row in base_df.iterrows():
        base = row.to_dict()
        r1 = dict(base)
        r1["days_since_last_trade"] = 1
        r2 = dict(base)
        r2["days_since_last_trade"] = 180
        stale_rows.extend([r1, r2])

    stale_preds = valuation_engine.predict_arrays(stale_rows)
    stale_widths = stale_preds["uncertainty_width_bps"].reshape(len(base_df), 2)
    assert np.all(stale_widths[:, 1] >= stale_widths[:, 0] - 1e-9), (
        "Higher staleness (180d vs 1d) produced narrower uncertainty interval."
    )


def test_pull_to_par_and_duration_sensitivity_invariant(
    valuation_engine: IlliquidValuationEngine,
) -> None:
    base_df, _ = generate_market_dataset(n_samples=40, seed=555)
    short_df = base_df.copy()
    long_df = base_df.copy()
    short_df["years_to_maturity"] = 0.5
    long_df["years_to_maturity"] = 12.0

    p_short = valuation_engine.predict_arrays(short_df)
    p_long = valuation_engine.predict_arrays(long_df)

    assert np.all(p_short["modified_duration"] > 0.0)
    assert np.all(p_short["dv01"] > 0.0)
    assert np.all(p_long["modified_duration"] > 0.0)
    assert np.all(p_long["dv01"] > 0.0)
    assert np.all(p_short["dv01"] < p_long["dv01"])


def test_out_of_sample_stress_regime_generalization(
    valuation_engine: IlliquidValuationEngine,
) -> None:
    stress_df, stress_curve = generate_stress_dataset(
        n_samples=1500, seed=999, base_curve=valuation_engine.curve
    )
    preds = valuation_engine.predict_arrays(stress_df, curve_override=stress_curve)
    metrics = evaluate_predictions(stress_df, preds, confidence_level=0.90)

    assert np.all(np.isfinite(preds["clean_price"]))
    assert np.all(preds["price_lower"] <= preds["clean_price"])
    assert np.all(preds["clean_price"] <= preds["price_upper"])
    assert metrics["empirical_coverage"] >= 0.72
    assert metrics["spread_mae_bps"] < 180.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"years_to_maturity": 0.01, "liquidity_tier": "HIGH"},
        {"years_to_maturity": 50.0, "liquidity_tier": "MEDIUM"},
        {"coupon_rate": 0.0, "years_to_maturity": 7.5},
        {"coupon_rate": 0.20, "liquidity_tier": "DISTRESSED", "credit_rating_notch": 20},
        {"days_since_last_trade": 1000, "liquidity_tier": "DISTRESSED"},
        {"issue_size_mm": 1.0, "liquidity_tier": "LOW"},
        {"issue_size_mm": 10000.0, "liquidity_tier": "HIGH"},
    ],
)
def test_adversarial_extreme_boundary_bonds(
    valuation_engine: IlliquidValuationEngine, overrides: Dict[str, object]
) -> None:
    payload: Dict[str, object] = {
        "instrument_id": "ADV_FUZZ",
        "face_value": 100.0,
        "coupon_rate": 0.05,
        "coupon_freq": 2,
        "years_to_maturity": 5.0,
        "credit_rating_notch": 8,
        "sector": "Energy",
        "issue_size_mm": 250.0,
        "days_since_last_trade": 15,
        "bid_ask_proxy_bps": 30.0,
        "liquidity_tier": "MEDIUM",
        "comparable_liquid_spread_bps": 140.0,
        "comparable_distance": 0.5,
        "market_volatility_regime": 1.2,
    }
    payload.update(overrides)
    bond = BondInstrument.model_validate(payload)
    res = valuation_engine.predict_one(bond)

    assert res.clean_price > 0.0
    assert res.price_lower > 0.0
    assert res.price_lower <= res.clean_price <= res.price_upper
    assert res.spread_lower_bps <= res.predicted_spread_bps <= res.spread_upper_bps
    assert res.modified_duration > 0.0
    assert res.dv01 > 0.0
    for field in NUMERIC_RESULT_KEYS:
        assert math.isfinite(getattr(res, field))


def test_single_vs_batch_determinism_parity(
    valuation_engine: IlliquidValuationEngine,
) -> None:
    df, _ = generate_market_dataset(n_samples=25, seed=888)
    batch_res = valuation_engine.predict_batch(df)
    for idx, row in df.iterrows():
        single_res = valuation_engine.predict_one(row.to_dict())
        b = batch_res[idx]
        assert single_res.instrument_id == b.instrument_id
        for key in NUMERIC_RESULT_KEYS:
            assert abs(getattr(single_res, key) - getattr(b, key)) < 1e-6


def test_100_concurrent_requests_exact_id_matching() -> None:
    async def _run_100_concurrent() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                payloads = [
                    {
                        "instrument_id": f"INV_CONC_{i:03d}",
                        "face_value": 100.0,
                        "coupon_rate": 0.04 + (i % 8) * 0.005,
                        "coupon_freq": [1, 2, 4][i % 3],
                        "years_to_maturity": 1.0 + (i % 20) * 0.75,
                        "credit_rating_notch": (i % 21) + 1,
                        "sector": SECTORS[i % len(SECTORS)],
                        "issue_size_mm": 25.0 + i * 12.0,
                        "days_since_last_trade": i * 2,
                        "bid_ask_proxy_bps": 5.0 + i * 1.5,
                        "liquidity_tier": LIQUIDITY_TIERS[i % 4],
                        "comparable_liquid_spread_bps": 40.0 + i * 5.0,
                        "comparable_distance": 0.1 + (i % 10) * 0.15,
                        "market_volatility_regime": 0.8 + (i % 5) * 0.25,
                    }
                    for i in range(100)
                ]
                responses = await asyncio.gather(
                    *(ac.post("/v1/valuate", json=p) for p in payloads)
                )
                assert all(r.status_code == 200 for r in responses)
                seen_ids = set()
                for req_payload, resp in zip(payloads, responses):
                    data = resp.json()
                    assert data["instrument_id"] == req_payload["instrument_id"]
                    assert data["instrument_id"] not in seen_ids
                    seen_ids.add(data["instrument_id"])
                    assert 0 < data["price_lower"] <= data["clean_price"] <= data["price_upper"]

    asyncio.run(_run_100_concurrent())
