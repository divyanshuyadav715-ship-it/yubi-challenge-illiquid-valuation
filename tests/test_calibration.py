"""Tests for Mondrian CQR calibration, zero data leakage, non-crossing, and save/load parity."""

from pathlib import Path

import numpy as np
import pytest

from src.data.generator import generate_market_dataset
from src.evaluation.metrics import evaluate_calibration_curve, evaluate_predictions
from src.models.cqr_engine import IlliquidValuationEngine, conformal_quantile, split_market_data


@pytest.fixture(scope="module")
def trained_setup():
    df, curve = generate_market_dataset(n_samples=12000, seed=42)
    train_df, calib_df, test_df = split_market_data(df, seed=42)
    engine = IlliquidValuationEngine(confidence_level=0.90, random_seed=42, curve=curve)
    engine.fit(train_df, calib_df)
    return engine, train_df, calib_df, test_df


def test_strict_data_split_disjoint(trained_setup) -> None:
    _, train_df, calib_df, test_df = trained_setup
    train_ids = set(train_df["instrument_id"])
    calib_ids = set(calib_df["instrument_id"])
    test_ids = set(test_df["instrument_id"])

    assert len(train_ids) + len(calib_ids) + len(test_ids) == 12000
    assert train_ids.isdisjoint(calib_ids)
    assert train_ids.isdisjoint(test_ids)
    assert calib_ids.isdisjoint(test_ids)


def test_leakage_guard_raises_on_overlapping_ids() -> None:
    df, curve = generate_market_dataset(n_samples=300, seed=11)
    engine = IlliquidValuationEngine(confidence_level=0.90, random_seed=11, curve=curve)
    with pytest.raises(ValueError, match="Data leakage detected"):
        engine.fit(df.iloc[:200], df.iloc[150:])


def test_empirical_coverage_and_tier_width_hierarchy(trained_setup) -> None:
    engine, _, _, test_df = trained_setup
    preds = engine.predict_arrays(test_df)
    metrics = evaluate_predictions(test_df, preds, confidence_level=0.90)

    # Overall empirical coverage must stay within +/- 3% of nominal 90%
    assert 0.87 <= metrics["empirical_coverage"] <= 0.93

    # Non-crossing spread and inverted price intervals across entire test set
    assert np.all(preds["spread_lower_bps"] <= preds["predicted_spread_bps"])
    assert np.all(preds["predicted_spread_bps"] <= preds["spread_upper_bps"])
    assert np.all(preds["price_lower"] <= preds["clean_price"])
    assert np.all(preds["clean_price"] <= preds["price_upper"])

    # Group-wise coverage & illiquid/distressed bonds have wider intervals than HIGH liquidity
    tiers = metrics["by_liquidity_tier"]
    for tier_name, stats in tiers.items():
        assert 0.85 <= stats["empirical_coverage"] <= 0.95, f"{tier_name} coverage out of range: {stats}"

    assert tiers["LOW"]["mean_width_bps"] > tiers["HIGH"]["mean_width_bps"]
    assert tiers["DISTRESSED"]["mean_width_bps"] > tiers["LOW"]["mean_width_bps"]

    # Calibration curve ECE check across 50%, 80%, 90%, 95%
    _, ece = evaluate_calibration_curve(engine, test_df)
    assert ece < 0.03


def test_small_group_falls_back_to_global_quantile() -> None:
    df, curve = generate_market_dataset(n_samples=600, seed=77)
    train_df, calib_df, _ = split_market_data(df, seed=77)
    # Require min 500 samples per group so every group triggers global fallback
    engine = IlliquidValuationEngine(confidence_level=0.90, min_group_samples=500, random_seed=77, curve=curve)
    engine.fit(train_df, calib_df)
    for q in engine.mondrian_quantiles_.values():
        assert np.isclose(q, engine.global_quantile_)


def test_conformal_quantile_exact_formula() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    # n=10, conf=0.80 -> ceil(11 * 0.80) = ceil(8.8) = 9 -> 9th element = 9.0
    assert conformal_quantile(scores, 0.80) == 9.0


def test_save_and_load_parity(tmp_path: Path, trained_setup) -> None:
    engine, _, _, test_df = trained_setup
    sample = test_df.iloc[:40].copy()
    artifact = tmp_path / "engine.joblib"
    engine.save(artifact)
    loaded = IlliquidValuationEngine.load(artifact)

    p1 = engine.predict_arrays(sample)
    p2 = loaded.predict_arrays(sample)
    for key in ("predicted_spread_bps", "spread_lower_bps", "spread_upper_bps", "clean_price", "price_lower", "price_upper"):
        np.testing.assert_allclose(p1[key], p2[key], atol=1e-9)
