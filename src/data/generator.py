"""Dynamic fixed-income market and out-of-sample stress regime data simulator."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.domain.pricing import (
    MAX_VALID_YTM,
    MIN_VALID_YTM,
    NelsonSiegelCurve,
    dcf_bond_price_and_sensitivities_batch,
)
from src.domain.schemas import LIQUIDITY_TIERS, SECTORS

SECTOR_SPREAD_MULTIPLIER = {
    "SovereignProxy": 0.35,
    "Utilities": 0.88,
    "Healthcare": 0.92,
    "Tech": 0.96,
    "Industrials": 1.02,
    "Financials": 1.12,
    "Energy": 1.22,
    "RealEstate": 1.30,
}

TIER_PARAMS = {
    "HIGH": {
        "prob": 0.30,
        "rating_range": (1, 10),
        "issue_log_mu": 6.6,
        "issue_log_sigma": 0.55,
        "staleness_mean": 2.5,
        "bid_ask_base": 5.0,
        "tier_spread_bps": 4.0,
        "noise_scale_bps": 12.0,
        "comp_dist_scale": 0.20,
    },
    "MEDIUM": {
        "prob": 0.30,
        "rating_range": (4, 14),
        "issue_log_mu": 5.5,
        "issue_log_sigma": 0.60,
        "staleness_mean": 14.0,
        "bid_ask_base": 20.0,
        "tier_spread_bps": 22.0,
        "noise_scale_bps": 28.0,
        "comp_dist_scale": 0.55,
    },
    "LOW": {
        "prob": 0.25,
        "rating_range": (7, 18),
        "issue_log_mu": 4.4,
        "issue_log_sigma": 0.65,
        "staleness_mean": 65.0,
        "bid_ask_base": 60.0,
        "tier_spread_bps": 65.0,
        "noise_scale_bps": 62.0,
        "comp_dist_scale": 1.10,
    },
    "DISTRESSED": {
        "prob": 0.15,
        "rating_range": (14, 21),
        "issue_log_mu": 3.6,
        "issue_log_sigma": 0.60,
        "staleness_mean": 145.0,
        "bid_ask_base": 165.0,
        "tier_spread_bps": 160.0,
        "noise_scale_bps": 145.0,
        "comp_dist_scale": 1.85,
    },
}


def _simulate_bonds(
    n_samples: int,
    seed: int,
    curve: NelsonSiegelCurve,
    vol_mean: float,
    vol_std: float,
    staleness_multiplier: float,
    bid_ask_multiplier: float,
    systemic_spread_shift_bps: float,
    noise_multiplier: float,
    id_prefix: str,
) -> Tuple[pd.DataFrame, NelsonSiegelCurve]:
    """Generate synthetic fixed-income instruments with economically grounded spread DGP."""
    rng = np.random.default_rng(seed)

    tier_probs = np.array([TIER_PARAMS[t]["prob"] for t in LIQUIDITY_TIERS], dtype=np.float64)
    tier_indices = rng.choice(len(LIQUIDITY_TIERS), size=n_samples, p=tier_probs)
    tiers = np.array([LIQUIDITY_TIERS[i] for i in tier_indices], dtype=object)

    sectors = rng.choice(SECTORS, size=n_samples)
    sector_mult = np.array([SECTOR_SPREAD_MULTIPLIER[s] for s in sectors], dtype=np.float64)

    face_values = np.full(n_samples, 100.0, dtype=np.float64)
    coupon_freqs = rng.choice(np.array([1, 2, 4], dtype=np.int64), size=n_samples, p=[0.20, 0.70, 0.10])
    # Mix of benchmark integer maturities and realistic fractional stub maturities
    years_to_maturity = np.round(
        np.clip(rng.lognormal(mean=1.55, sigma=0.72, size=n_samples), 0.25, 30.0),
        4,
    )

    credit_rating_notch = np.empty(n_samples, dtype=np.int64)
    issue_size_mm = np.empty(n_samples, dtype=np.float64)
    days_since_last_trade = np.empty(n_samples, dtype=np.int64)
    bid_ask_proxy_bps = np.empty(n_samples, dtype=np.float64)
    comparable_distance = np.empty(n_samples, dtype=np.float64)
    tier_spread_component = np.empty(n_samples, dtype=np.float64)
    base_noise_scale = np.empty(n_samples, dtype=np.float64)

    vol_base = rng.gamma(
        shape=(vol_mean / vol_std) ** 2,
        scale=(vol_std ** 2) / vol_mean,
        size=n_samples,
    )
    # In baseline markets, ~10% of observations capture brief volatility episodes so trees learn high-vol slopes
    if systemic_spread_shift_bps == 0.0:
        spike_mask = rng.random(n_samples) < 0.10
        vol_base = np.where(spike_mask, vol_base + rng.uniform(0.5, 1.3, size=n_samples), vol_base)

    market_volatility_regime = np.round(np.clip(vol_base, 0.4, 6.0), 4)

    for idx, tier in enumerate(LIQUIDITY_TIERS):
        mask = tiers == tier
        count = int(np.sum(mask))
        if count == 0:
            continue
        p = TIER_PARAMS[tier]
        r_lo, r_hi = p["rating_range"]
        credit_rating_notch[mask] = rng.integers(r_lo, r_hi + 1, size=count)
        issue_size_mm[mask] = np.round(
            np.clip(rng.lognormal(mean=p["issue_log_mu"], sigma=p["issue_log_sigma"], size=count), 5.0, 5000.0),
            2,
        )
        raw_days = rng.exponential(scale=p["staleness_mean"] * staleness_multiplier, size=count)
        days_since_last_trade[mask] = np.clip(np.rint(raw_days).astype(np.int64), 0, 730)

        vol_sub = market_volatility_regime[mask]
        bid_ask_proxy_bps[mask] = np.round(
            np.clip(
                p["bid_ask_base"] * bid_ask_multiplier * (0.65 + 0.35 * vol_sub) * rng.lognormal(0.0, 0.32, size=count),
                1.0,
                1500.0,
            ),
            2,
        )
        comparable_distance[mask] = np.round(
            np.clip(rng.exponential(scale=p["comp_dist_scale"], size=count), 0.02, 8.0),
            4,
        )
        tier_spread_component[mask] = p["tier_spread_bps"]
        base_noise_scale[mask] = p["noise_scale_bps"]

    # Fundamental credit spread (strictly increasing & convex with rating notch)
    credit_base_bps = (
        18.0 * np.exp(0.195 * (credit_rating_notch - 1))
        - 10.0
        + 1.6 * np.maximum(0, credit_rating_notch - 10) ** 2
    )
    # Maturity slope of credit spread
    maturity_term_bps = (12.0 + 1.8 * credit_rating_notch) * np.log1p(years_to_maturity) / np.log1p(10.0)

    # Comparable liquid spread tracks credit + sector + maturity + systemic market widening
    comp_tracking_noise = rng.normal(0.0, 12.0 + 25.0 * comparable_distance)
    comparable_liquid_spread_bps = np.round(
        np.maximum(
            2.0,
            credit_base_bps * sector_mult * (0.85 + 0.15 * market_volatility_regime)
            + 0.7 * maturity_term_bps
            + systemic_spread_shift_bps * (0.65 + 0.05 * credit_rating_notch)
            + comp_tracking_noise,
        ),
        2,
    )

    # Realistic coupon rate anchored around curve + initial credit risk at issuance
    risk_free_yields = curve.yield_at(years_to_maturity)
    coupon_rate = np.round(
        np.clip(
            risk_free_yields + 0.85 * (credit_base_bps * sector_mult) / 1e4 + rng.normal(0.0, 0.004, size=n_samples),
            0.0,
            0.22,
        ),
        4,
    )

    # Illiquidity & staleness premium (monotone in staleness, inverse in issue size)
    size_scarcity = np.maximum(0.0, 7.2 - np.log(issue_size_mm))
    staleness_premium_bps = (
        14.0 * np.log1p(days_since_last_trade) * (1.0 + 0.35 * size_scarcity) * (0.7 + 0.3 * market_volatility_regime)
    )
    microstructure_bps = 0.38 * bid_ask_proxy_bps

    # Structural expected spread (anchored by credit curve + observable liquid comps + illiquidity)
    expected_spread_bps = (
        0.55 * credit_base_bps * sector_mult * (0.78 + 0.22 * market_volatility_regime)
        + 0.45 * comparable_liquid_spread_bps
        + 0.65 * maturity_term_bps
        + staleness_premium_bps
        + microstructure_bps
        + tier_spread_component
        + 0.20 * systemic_spread_shift_bps * (0.65 + 0.05 * credit_rating_notch)
    )

    # Heteroscedastic aleatoric + epistemic spread noise (larger for illiquid/stale/small/high-vol/distant-comp)
    heteroscedastic_sigma = (
        base_noise_scale
        * (0.65 + 0.25 * np.log1p(days_since_last_trade) / 4.0)
        * (0.75 + 0.15 * size_scarcity)
        * (0.70 + 0.30 * market_volatility_regime)
        * (0.85 + 0.15 * comparable_distance)
        * noise_multiplier
    )
    # Mild heavy-tailed Student-t(df=7) innovations normalized to unit std
    t_scale = np.sqrt(7.0 / (7.0 - 2.0))
    innovations = rng.standard_t(df=7, size=n_samples) / t_scale
    true_spread_bps = np.maximum(1.0, expected_spread_bps + heteroscedastic_sigma * innovations)

    true_ytm = np.clip(risk_free_yields + true_spread_bps / 1e4, MIN_VALID_YTM, MAX_VALID_YTM)
    true_clean_price, _, _ = dcf_bond_price_and_sensitivities_batch(
        face_values=face_values,
        coupon_rates=coupon_rate,
        coupon_freqs=coupon_freqs,
        years_to_maturity=years_to_maturity,
        ytms=true_ytm,
    )

    df = pd.DataFrame(
        {
            "instrument_id": [f"{id_prefix}_{i:06d}" for i in range(n_samples)],
            "face_value": face_values,
            "coupon_rate": coupon_rate,
            "coupon_freq": coupon_freqs,
            "years_to_maturity": years_to_maturity,
            "credit_rating_notch": credit_rating_notch,
            "sector": sectors,
            "issue_size_mm": issue_size_mm,
            "days_since_last_trade": days_since_last_trade,
            "bid_ask_proxy_bps": bid_ask_proxy_bps,
            "liquidity_tier": tiers,
            "comparable_liquid_spread_bps": comparable_liquid_spread_bps,
            "comparable_distance": comparable_distance,
            "market_volatility_regime": market_volatility_regime,
            "risk_free_yield": np.round(risk_free_yields, 6),
            "true_spread_bps": np.round(true_spread_bps, 4),
            "true_ytm": np.round(true_ytm, 6),
            "true_clean_price": np.round(true_clean_price, 6),
        }
    )
    return df, curve


def generate_market_dataset(
    n_samples: int = 12000,
    seed: int = 42,
    curve: NelsonSiegelCurve | None = None,
) -> Tuple[pd.DataFrame, NelsonSiegelCurve]:
    """Generate the baseline fixed-income dataset under normal market conditions."""
    base_curve = curve or NelsonSiegelCurve()
    return _simulate_bonds(
        n_samples=n_samples,
        seed=seed,
        curve=base_curve,
        vol_mean=1.0,
        vol_std=0.22,
        staleness_multiplier=1.0,
        bid_ask_multiplier=1.0,
        systemic_spread_shift_bps=0.0,
        noise_multiplier=1.0,
        id_prefix="MKT",
    )


def generate_stress_dataset(
    n_samples: int = 2000,
    seed: int = 999,
    base_curve: NelsonSiegelCurve | None = None,
) -> Tuple[pd.DataFrame, NelsonSiegelCurve]:
    """Generate out-of-sample stress regime (+50 bps curve shift, elevated vol, wider spreads, stale trades)."""
    curve = (base_curve or NelsonSiegelCurve()).shifted(parallel_shift_bps=50.0)
    return _simulate_bonds(
        n_samples=n_samples,
        seed=seed,
        curve=curve,
        vol_mean=2.0,
        vol_std=0.45,
        staleness_multiplier=1.75,
        bid_ask_multiplier=1.60,
        systemic_spread_shift_bps=35.0,
        noise_multiplier=1.25,
        id_prefix="STRESS",
    )
