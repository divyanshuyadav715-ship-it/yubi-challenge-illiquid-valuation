"""Locust load test simulating concurrent single & batch valuation traffic."""

import random
from typing import Dict, List

from locust import HttpUser, between, task

SECTORS = (
    "Financials",
    "Energy",
    "Industrials",
    "Utilities",
    "Tech",
    "Healthcare",
    "RealEstate",
    "SovereignProxy",
)
TIERS = ("HIGH", "MEDIUM", "LOW", "DISTRESSED")


def _random_bond(idx: int) -> Dict[str, object]:
    tier = random.choice(TIERS)
    rating_bounds = {
        "HIGH": (1, 10),
        "MEDIUM": (4, 14),
        "LOW": (7, 18),
        "DISTRESSED": (14, 21),
    }[tier]
    rating = random.randint(*rating_bounds)
    return {
        "instrument_id": f"LOAD_{idx:06d}",
        "face_value": 100.0,
        "coupon_rate": round(random.uniform(0.02, 0.14), 4),
        "coupon_freq": random.choice([1, 2, 4]),
        "years_to_maturity": round(random.uniform(0.5, 25.0), 2),
        "credit_rating_notch": rating,
        "sector": random.choice(SECTORS),
        "issue_size_mm": round(random.uniform(15.0, 2500.0), 2),
        "days_since_last_trade": random.randint(0, 240),
        "bid_ask_proxy_bps": round(random.uniform(3.0, 250.0), 2),
        "liquidity_tier": tier,
        "comparable_liquid_spread_bps": round(random.uniform(25.0, 900.0), 2),
        "comparable_distance": round(random.uniform(0.05, 3.0), 3),
        "market_volatility_regime": round(random.uniform(0.7, 2.2), 3),
    }


# Fixed pool to mimic realistic hot/warm cache skew (~35% repeat instruments) + fresh instruments
HOT_POOL: List[Dict[str, object]] = [_random_bond(i) for i in range(40)]


class ValuationApiUser(HttpUser):
    """Simulated quantitative trading & risk client querying FastAPI endpoints."""

    wait_time = between(0.01, 0.05)

    @task(4)
    def valuate_single(self) -> None:
        if random.random() < 0.35:
            payload = dict(random.choice(HOT_POOL))
        else:
            payload = _random_bond(random.randint(1000, 999999))
        self.client.post("/v1/valuate", json=payload, name="/v1/valuate")

    @task(1)
    def valuate_batch(self) -> None:
        batch = [_random_bond(random.randint(1000, 999999)) for _ in range(25)]
        self.client.post("/v1/valuate/batch", json=batch, name="/v1/valuate/batch (25)")
