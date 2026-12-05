"""Statistical accuracy and conformal uncertainty calibration metrics."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.domain.pricing import NelsonSiegelCurve
from src.domain.schemas import LIQUIDITY_TIERS
from src.models.cqr_engine import IlliquidValuationEngine


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Compute mean Winkler interval score (lower is better; penalizes width and miscoverage)."""
    width = upper - lower
    below = (lower - y_true) * (y_true < lower)
    above = (y_true - upper) * (y_true > upper)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def evaluate_predictions(
    df: pd.DataFrame,
    preds: Dict[str, np.ndarray],
    confidence_level: float = 0.90,
) -> Dict[str, object]:
    """Compute point error, coverage, sharpness, Winkler score, and per-tier breakdown."""
    y_spread = df["true_spread_bps"].to_numpy(dtype=np.float64)
    y_price = df["true_clean_price"].to_numpy(dtype=np.float64)

    pred_spread = preds["predicted_spread_bps"]
    s_low = preds["spread_lower_bps"]
    s_high = preds["spread_upper_bps"]

    pred_price = preds["clean_price"]
    p_low = preds["price_lower"]
    p_high = preds["price_upper"]

    tiers = df["liquidity_tier"].astype(str).to_numpy()
    alpha = 1.0 - confidence_level

    covered_spread = (y_spread >= s_low) & (y_spread <= s_high)
    covered_price = (y_price >= p_low) & (y_price <= p_high)
    width_bps = s_high - s_low

    by_tier: Dict[str, Dict[str, float]] = {}
    for tier in LIQUIDITY_TIERS:
        mask = tiers == tier
        if not np.any(mask):
            continue
        by_tier[tier] = {
            "count": int(np.sum(mask)),
            "empirical_coverage": float(np.mean(covered_spread[mask])),
            "price_coverage": float(np.mean(covered_price[mask])),
            "mean_width_bps": float(np.mean(width_bps[mask])),
            "median_width_bps": float(np.median(width_bps[mask])),
            "spread_mae_bps": float(np.mean(np.abs(y_spread[mask] - pred_spread[mask]))),
            "winkler_score_bps": compute_winkler_score(
                y_spread[mask], s_low[mask], s_high[mask], alpha=alpha
            ),
        }

    return {
        "n_samples": int(len(df)),
        "nominal_confidence": float(confidence_level),
        "spread_mae_bps": float(np.mean(np.abs(y_spread - pred_spread))),
        "spread_rmse_bps": float(np.sqrt(np.mean((y_spread - pred_spread) ** 2))),
        "price_mae": float(np.mean(np.abs(y_price - pred_price))),
        "price_rmse": float(np.sqrt(np.mean((y_price - pred_price) ** 2))),
        "empirical_coverage": float(np.mean(covered_spread)),
        "price_coverage": float(np.mean(covered_price)),
        "mean_interval_width_bps": float(np.mean(width_bps)),
        "winkler_score_bps": compute_winkler_score(y_spread, s_low, s_high, alpha=alpha),
        "by_liquidity_tier": by_tier,
    }


def evaluate_calibration_curve(
    engine: IlliquidValuationEngine,
    df: pd.DataFrame,
    confidence_levels: Iterable[float] = (0.50, 0.80, 0.90, 0.95),
    curve_override: Optional[NelsonSiegelCurve] = None,
) -> Tuple[List[Dict[str, float]], float]:
    """Compute nominal vs empirical coverage across confidence levels and Expected Calibration Error."""
    y_spread = df["true_spread_bps"].to_numpy(dtype=np.float64)
    curve_points: List[Dict[str, float]] = []
    abs_errors: List[float] = []

    for level in confidence_levels:
        preds = engine.predict_arrays(df, confidence_level=level, curve_override=curve_override)
        covered = (y_spread >= preds["spread_lower_bps"]) & (y_spread <= preds["spread_upper_bps"])
        emp_cov = float(np.mean(covered))
        mean_width = float(np.mean(preds["uncertainty_width_bps"]))
        abs_err = abs(emp_cov - float(level))
        abs_errors.append(abs_err)
        curve_points.append(
            {
                "nominal_coverage": float(level),
                "empirical_coverage": emp_cov,
                "calibration_gap": emp_cov - float(level),
                "mean_width_bps": mean_width,
            }
        )

    ece = float(np.mean(abs_errors)) if abs_errors else 0.0
    return curve_points, ece
