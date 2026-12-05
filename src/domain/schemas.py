"""Strict Pydantic v2 domain schemas for fixed-income instruments and valuations."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
LIQUIDITY_TIERS = ("HIGH", "MEDIUM", "LOW", "DISTRESSED")

SectorType = Literal[
    "Financials",
    "Energy",
    "Industrials",
    "Utilities",
    "Tech",
    "Healthcare",
    "RealEstate",
    "SovereignProxy",
]
LiquidityTierType = Literal["HIGH", "MEDIUM", "LOW", "DISTRESSED"]
ConfidenceFlagType = Literal[
    "HIGH_CONFIDENCE",
    "MODERATE_CONFIDENCE",
    "LOW_CONFIDENCE",
    "STRESSED_WIDE_INTERVAL",
]


class BondInstrument(BaseModel):
    """Input representation of a fixed-income bond for valuation & uncertainty calibration."""

    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)

    instrument_id: str = Field(..., min_length=1, max_length=128)
    face_value: float = Field(default=100.0, gt=0.0, le=1e9)
    coupon_rate: float = Field(..., ge=0.0, le=1.0)
    coupon_freq: Literal[1, 2, 4] = Field(default=2)
    years_to_maturity: float = Field(..., gt=0.0, le=100.0)
    credit_rating_notch: int = Field(..., ge=1, le=21)
    sector: SectorType
    issue_size_mm: float = Field(..., gt=0.0, le=1e6)
    days_since_last_trade: int = Field(..., ge=0, le=10000)
    bid_ask_proxy_bps: float = Field(..., ge=0.0, le=10000.0)
    liquidity_tier: LiquidityTierType
    comparable_liquid_spread_bps: float = Field(..., ge=-500.0, le=10000.0)
    comparable_distance: float = Field(..., ge=0.0, le=100.0)
    market_volatility_regime: float = Field(..., gt=0.0, le=20.0)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_non_finite_numbers(cls, value: object) -> object:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Numeric fields must be finite (no NaN or Inf).")
        return value


class ValuationResult(BaseModel):
    """Calibrated point valuation and conformal prediction intervals for a bond."""

    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)

    instrument_id: str = Field(..., min_length=1, max_length=128)
    predicted_spread_bps: float
    spread_lower_bps: float
    spread_upper_bps: float
    ytm_point: float
    ytm_lower: float
    ytm_upper: float
    clean_price: float = Field(..., gt=0.0)
    price_lower: float = Field(..., gt=0.0)
    price_upper: float = Field(..., gt=0.0)
    modified_duration: float = Field(..., ge=0.0)
    dv01: float = Field(..., ge=0.0)
    uncertainty_width_bps: float = Field(..., ge=0.0)
    confidence_level: float = Field(..., gt=0.0, lt=1.0)
    liquidity_tier: LiquidityTierType
    confidence_flag: ConfidenceFlagType

    @model_validator(mode="after")
    def _validate_interval_invariants(self) -> "ValuationResult":
        eps = 1e-6
        if not (
            self.spread_lower_bps - eps
            <= self.predicted_spread_bps
            <= self.spread_upper_bps + eps
        ):
            raise ValueError(
                "Spread interval ordering violated: "
                f"{self.spread_lower_bps} <= {self.predicted_spread_bps} <= {self.spread_upper_bps}"
            )
        if not (self.ytm_lower - eps <= self.ytm_point <= self.ytm_upper + eps):
            raise ValueError(
                "YTM interval ordering violated: "
                f"{self.ytm_lower} <= {self.ytm_point} <= {self.ytm_upper}"
            )
        if not (self.price_lower - eps <= self.clean_price <= self.price_upper + eps):
            raise ValueError(
                "Price interval ordering violated: "
                f"{self.price_lower} <= {self.clean_price} <= {self.price_upper}"
            )
        return self
