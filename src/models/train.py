"""Training and calibration entrypoint for the Illiquid Valuation CQR Engine."""

from __future__ import annotations

import json
import time

from src.config import settings
from src.data.generator import generate_market_dataset
from src.evaluation.metrics import evaluate_calibration_curve, evaluate_predictions
from src.models.cqr_engine import IlliquidValuationEngine, split_market_data


def train_and_evaluate() -> dict:
    """Generate market dataset, train/calibrate CQR engine, evaluate, and persist artifact."""
    t0 = time.perf_counter()
    df, curve = generate_market_dataset(
        n_samples=settings.n_synthetic_bonds,
        seed=settings.random_seed,
    )
    train_df, calib_df, test_df = split_market_data(df, seed=settings.random_seed)

    engine = IlliquidValuationEngine(
        confidence_level=settings.default_confidence_level,
        min_group_samples=settings.min_mondrian_group_samples,
        random_seed=settings.random_seed,
        curve=curve,
    )
    engine.fit(train_df, calib_df)
    artifact_path = engine.save(settings.model_path)
    elapsed_train = time.perf_counter() - t0

    preds_test = engine.predict_arrays(test_df)
    test_metrics = evaluate_predictions(
        test_df, preds_test, confidence_level=settings.default_confidence_level
    )
    cal_curve, ece = evaluate_calibration_curve(engine, test_df)

    summary = {
        "training_seconds": round(elapsed_train, 3),
        "artifact_path": str(artifact_path),
        "splits": {"train": len(train_df), "calib": len(calib_df), "test": len(test_df)},
        "mondrian_quantiles_bps": {k: round(v, 3) for k, v in engine.mondrian_quantiles_.items()},
        "test_metrics": test_metrics,
        "ece": round(ece, 5),
        "calibration_curve": cal_curve,
    }
    return summary


if __name__ == "__main__":
    report = train_and_evaluate()
    print(json.dumps(report, indent=2))
