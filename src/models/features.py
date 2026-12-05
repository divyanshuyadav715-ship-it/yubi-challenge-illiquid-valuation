"""Reproducible Scikit-Learn / Pandas feature engineering pipeline for bond spread modeling."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.domain.schemas import BondInstrument, LIQUIDITY_TIERS, SECTORS

TIER_ORDINAL_MAP: dict[str, int] = {tier: idx for idx, tier in enumerate(LIQUIDITY_TIERS)}

FEATURE_SPECS: Tuple[Tuple[str, int], ...] = (
    ("credit_rating_notch", 1),
    ("credit_rating_sq", 1),
    ("credit_rating_hy_hinge", 1),
    ("log_issue_size_mm", -1),
    ("log1p_days_since_last_trade", 1),
    ("days_since_last_trade", 1),
    ("staleness_vol_interaction", 1),
    ("staleness_scarcity_interaction", 1),
    ("comparable_liquid_spread_bps", 1),
    ("comparable_distance", 0),
    ("comp_spread_x_distance", 0),
    ("bid_ask_proxy_bps", 1),
    ("market_volatility_regime", 1),
    ("years_to_maturity", 0),
    ("log1p_maturity", 0),
    ("maturity_bucket", 0),
    ("coupon_rate", 0),
    ("coupon_freq", 0),
    ("liquidity_tier_ord", 1),
)

SECTOR_COLUMNS: Tuple[str, ...] = tuple(f"sector_{s}" for s in SECTORS)
TIER_COLUMNS: Tuple[str, ...] = tuple(f"tier_{t}" for t in LIQUIDITY_TIERS)

NUMERIC_DEFAULTS: dict[str, float] = {
    "face_value": 100.0,
    "coupon_rate": 0.05,
    "coupon_freq": 2.0,
    "years_to_maturity": 5.0,
    "credit_rating_notch": 8.0,
    "issue_size_mm": 250.0,
    "days_since_last_trade": 10.0,
    "bid_ask_proxy_bps": 25.0,
    "comparable_liquid_spread_bps": 120.0,
    "comparable_distance": 0.5,
    "market_volatility_regime": 1.0,
}

NUMERIC_BOUNDS: dict[str, Tuple[float, float]] = {
    "face_value": (1e-3, 1e9),
    "coupon_rate": (0.0, 1.0),
    "coupon_freq": (1.0, 4.0),
    "years_to_maturity": (1e-4, 100.0),
    "credit_rating_notch": (1.0, 21.0),
    "issue_size_mm": (1e-3, 1e6),
    "days_since_last_trade": (0.0, 10000.0),
    "bid_ask_proxy_bps": (0.0, 10000.0),
    "comparable_liquid_spread_bps": (-500.0, 10000.0),
    "comparable_distance": (0.0, 100.0),
    "market_volatility_regime": (0.05, 20.0),
}


def records_to_dataframe(
    inputs: Union[pd.DataFrame, Sequence[BondInstrument], Sequence[Mapping[str, object]], BondInstrument],
) -> pd.DataFrame:
    """Normalize BondInstrument(s), mappings, or DataFrame into a standardized DataFrame."""
    if isinstance(inputs, pd.DataFrame):
        return inputs.copy()
    if isinstance(inputs, BondInstrument):
        return pd.DataFrame([inputs.model_dump()])
    if isinstance(inputs, Iterable):
        rows = [
            item.model_dump() if isinstance(item, BondInstrument) else dict(item)
            for item in inputs
        ]
        if not rows:
            return pd.DataFrame(columns=list(NUMERIC_DEFAULTS.keys()) + ["sector", "liquidity_tier", "instrument_id"])
        return pd.DataFrame(rows)
    raise TypeError(f"Unsupported input type for feature extraction: {type(inputs)!r}")


class BondFeatureExtractor(BaseEstimator, TransformerMixin):
    """Domain-engineered, leak-free feature transformer for illiquid bond spreads."""

    def __init__(self) -> None:
        self.numeric_medians_: dict[str, float] = dict(NUMERIC_DEFAULTS)
        self.feature_names_: Tuple[str, ...] = (
            tuple(name for name, _ in FEATURE_SPECS) + SECTOR_COLUMNS + TIER_COLUMNS
        )
        self.monotone_constraints_: Tuple[int, ...] = (
            tuple(constraint for _, constraint in FEATURE_SPECS)
            + (0,) * len(SECTOR_COLUMNS)
            + (0,) * len(TIER_COLUMNS)
        )
        # Dispersion models enforce strict +1 uncertainty monotonicity on staleness/tier/vol
        # and mask unconstrained tier one-hot columns so tier acts strictly through liquidity_tier_ord.
        self.dispersion_monotone_constraints_: Tuple[int, ...] = (
            (
                1,   # credit_rating_notch
                1,   # credit_rating_sq
                1,   # credit_rating_hy_hinge
                -1,  # log_issue_size_mm
                1,   # log1p_days_since_last_trade
                1,   # days_since_last_trade
                1,   # staleness_vol_interaction
                1,   # staleness_scarcity_interaction
                0,   # comparable_liquid_spread_bps
                1,   # comparable_distance
                0,   # comp_spread_x_distance
                1,   # bid_ask_proxy_bps
                1,   # market_volatility_regime
                0,   # years_to_maturity
                0,   # log1p_maturity
                0,   # maturity_bucket
                0,   # coupon_rate
                0,   # coupon_freq
                1,   # liquidity_tier_ord
            )
            + (0,) * len(SECTOR_COLUMNS)
            + (0,) * len(TIER_COLUMNS)
        )
        self.n_base_plus_sector_: int = len(FEATURE_SPECS) + len(SECTOR_COLUMNS)

    def fit(self, X: Union[pd.DataFrame, Sequence[BondInstrument]], y: object = None) -> "BondFeatureExtractor":
        """Learn safe training medians for missing/corrupt numeric fallback."""
        df = records_to_dataframe(X)
        medians: dict[str, float] = {}
        for col, default_val in NUMERIC_DEFAULTS.items():
            if col in df.columns:
                series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                med = float(series.median()) if series.notna().any() else default_val
                lo, hi = NUMERIC_BOUNDS[col]
                medians[col] = float(np.clip(med, lo, hi))
            else:
                medians[col] = default_val
        self.numeric_medians_ = medians
        return self

    def _clean_numeric_column(self, df: pd.DataFrame, col: str) -> np.ndarray:
        lo, hi = NUMERIC_BOUNDS[col]
        fallback = self.numeric_medians_.get(col, NUMERIC_DEFAULTS[col])
        if col not in df.columns:
            return np.full(len(df), fallback, dtype=np.float64)
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        arr = np.where(np.isfinite(arr), arr, fallback)
        return np.clip(arr, lo, hi)

    def transform(
        self, X: Union[pd.DataFrame, Sequence[BondInstrument], Sequence[Mapping[str, object]], BondInstrument]
    ) -> np.ndarray:
        """Transform bond records into a deterministic float64 feature matrix."""
        if isinstance(X, BondInstrument):
            return self._transform_instruments([X])
        if isinstance(X, (list, tuple)) and X and isinstance(X[0], BondInstrument):
            return self._transform_instruments(X)  # type: ignore[arg-type]

        df = records_to_dataframe(X)
        n = len(df)
        if n == 0:
            return np.empty((0, len(self.feature_names_)), dtype=np.float64)

        rating = self._clean_numeric_column(df, "credit_rating_notch")
        issue_size = self._clean_numeric_column(df, "issue_size_mm")
        days = self._clean_numeric_column(df, "days_since_last_trade")
        bid_ask = self._clean_numeric_column(df, "bid_ask_proxy_bps")
        comp_spread = self._clean_numeric_column(df, "comparable_liquid_spread_bps")
        comp_dist = self._clean_numeric_column(df, "comparable_distance")
        vol = self._clean_numeric_column(df, "market_volatility_regime")
        ttm = self._clean_numeric_column(df, "years_to_maturity")
        coupon = self._clean_numeric_column(df, "coupon_rate")
        freq = self._clean_numeric_column(df, "coupon_freq")

        log_issue = np.log(issue_size)
        log1p_days = np.log1p(days)
        size_scarcity = np.maximum(0.0, 7.2 - log_issue)
        maturity_bucket = np.digitize(ttm, bins=[1.0, 3.0, 7.0, 15.0]).astype(np.float64)

        tiers_raw = (
            df["liquidity_tier"].astype(str).tolist()
            if "liquidity_tier" in df.columns
            else ["LOW"] * n
        )
        tier_ord = np.array([TIER_ORDINAL_MAP.get(t, 2) for t in tiers_raw], dtype=np.float64)

        base_cols = np.column_stack(
            [
                rating,
                rating ** 2,
                np.maximum(0.0, rating - 10.0) ** 2,
                log_issue,
                log1p_days,
                days,
                log1p_days * vol,
                log1p_days * size_scarcity,
                comp_spread,
                comp_dist,
                comp_spread * comp_dist,
                bid_ask,
                vol,
                ttm,
                np.log1p(ttm),
                maturity_bucket,
                coupon,
                freq,
                tier_ord,
            ]
        )

        sectors_raw = (
            df["sector"].astype(str).to_numpy()
            if "sector" in df.columns
            else np.array(["Industrials"] * n)
        )
        sector_ohe = np.column_stack([(sectors_raw == s).astype(np.float64) for s in SECTORS])

        tiers_arr = np.array(tiers_raw, dtype=object)
        tier_ohe = np.column_stack([(tiers_arr == t).astype(np.float64) for t in LIQUIDITY_TIERS])

        features = np.hstack([base_cols, sector_ohe, tier_ohe])
        return np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)

    def _transform_instruments(self, instruments: Sequence[BondInstrument]) -> np.ndarray:
        """Zero-DataFrame vectorized feature extraction for BondInstrument sequences."""
        n = len(instruments)
        out = np.zeros((n, len(self.feature_names_)), dtype=np.float64)
        sector_offset = len(FEATURE_SPECS)
        tier_offset = sector_offset + len(SECTORS)
        sector_idx_map = {s: idx for idx, s in enumerate(SECTORS)}

        for i, b in enumerate(instruments):
            rating = float(np.clip(b.credit_rating_notch, *NUMERIC_BOUNDS["credit_rating_notch"]))
            issue_size = float(np.clip(b.issue_size_mm, *NUMERIC_BOUNDS["issue_size_mm"]))
            days = float(np.clip(b.days_since_last_trade, *NUMERIC_BOUNDS["days_since_last_trade"]))
            bid_ask = float(np.clip(b.bid_ask_proxy_bps, *NUMERIC_BOUNDS["bid_ask_proxy_bps"]))
            comp_spread = float(
                np.clip(b.comparable_liquid_spread_bps, *NUMERIC_BOUNDS["comparable_liquid_spread_bps"])
            )
            comp_dist = float(np.clip(b.comparable_distance, *NUMERIC_BOUNDS["comparable_distance"]))
            vol = float(np.clip(b.market_volatility_regime, *NUMERIC_BOUNDS["market_volatility_regime"]))
            ttm = float(np.clip(b.years_to_maturity, *NUMERIC_BOUNDS["years_to_maturity"]))
            coupon = float(np.clip(b.coupon_rate, *NUMERIC_BOUNDS["coupon_rate"]))
            freq = float(np.clip(b.coupon_freq, *NUMERIC_BOUNDS["coupon_freq"]))

            log_issue = float(np.log(issue_size))
            log1p_days = float(np.log1p(days))
            size_scarcity = max(0.0, 7.2 - log_issue)
            if ttm < 1.0:
                mat_bucket = 0.0
            elif ttm < 3.0:
                mat_bucket = 1.0
            elif ttm < 7.0:
                mat_bucket = 2.0
            elif ttm < 15.0:
                mat_bucket = 3.0
            else:
                mat_bucket = 4.0

            tier_ord = float(TIER_ORDINAL_MAP.get(b.liquidity_tier, 2))
            out[i, 0] = rating
            out[i, 1] = rating * rating
            out[i, 2] = max(0.0, rating - 10.0) ** 2
            out[i, 3] = log_issue
            out[i, 4] = log1p_days
            out[i, 5] = days
            out[i, 6] = log1p_days * vol
            out[i, 7] = log1p_days * size_scarcity
            out[i, 8] = comp_spread
            out[i, 9] = comp_dist
            out[i, 10] = comp_spread * comp_dist
            out[i, 11] = bid_ask
            out[i, 12] = vol
            out[i, 13] = ttm
            out[i, 14] = float(np.log1p(ttm))
            out[i, 15] = mat_bucket
            out[i, 16] = coupon
            out[i, 17] = freq
            out[i, 18] = tier_ord

            s_idx = sector_idx_map.get(b.sector)
            if s_idx is not None:
                out[i, sector_offset + s_idx] = 1.0
            t_idx = TIER_ORDINAL_MAP.get(b.liquidity_tier)
            if t_idx is not None:
                out[i, tier_offset + t_idx] = 1.0

        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return feature names for scikit-learn compatibility."""
        return np.array(self.feature_names_, dtype=object)

    def to_dispersion_matrix(self, X: np.ndarray) -> np.ndarray:
        """Zero out unconstrained tier one-hot columns so tier acts strictly via liquidity_tier_ord."""
        X_disp = X.copy()
        X_disp[:, self.n_base_plus_sector_ :] = 0.0
        return X_disp
