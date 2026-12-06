"""End-to-end training, calibration, invariant verification, and benchmark runner."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from src.config import settings
from src.data.generator import generate_market_dataset, generate_stress_dataset
from src.domain.schemas import LIQUIDITY_TIERS
from src.evaluation.metrics import evaluate_calibration_curve, evaluate_predictions
from src.models.cqr_engine import IlliquidValuationEngine, split_market_data


def _summarize_width_distributions(
    tiers: np.ndarray, widths: np.ndarray
) -> Dict[str, Dict[str, object]]:
    """Compute exact quartile & whisker summary plus bounded sample points per tier for plotting."""
    summary: Dict[str, Dict[str, object]] = {}
    for tier in LIQUIDITY_TIERS:
        mask = tiers == tier
        vals = widths[mask]
        if len(vals) == 0:
            continue
        q05, q25, q50, q75, q95 = np.percentile(vals, [5, 25, 50, 75, 95])
        summary[tier] = {
            "min": round(float(np.min(vals)), 3),
            "p05": round(float(q05), 3),
            "q1": round(float(q25), 3),
            "median": round(float(q50), 3),
            "q3": round(float(q75), 3),
            "p95": round(float(q95), 3),
            "max": round(float(np.max(vals)), 3),
            "mean": round(float(np.mean(vals)), 3),
            # Bounded deterministic subsample (max 250 pts/tier) for rich UI boxplots
            "sample_widths_bps": [round(float(x), 2) for x in vals[:250]],
        }
    return summary


def _run_latency_and_throughput_benchmark(
    engine: IlliquidValuationEngine, test_df
) -> Dict[str, object]:
    records = test_df.to_dict(orient="records")
    # Warmup JIT / XGBoost thread pool
    _ = engine.predict_one(records[0])
    _ = engine.predict_batch(test_df.iloc[:100])

    # Single-item latency over 250 calls
    n_single = min(250, len(records))
    single_latencies_ms: List[float] = []
    for i in range(n_single):
        t0 = time.perf_counter()
        _ = engine.predict_one(records[i])
        single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(single_latencies_ms, dtype=np.float64)

    # Vectorized batch throughput over 5,000 bonds (tiled deterministically from test_df)
    repeat_factor = (5000 // len(test_df)) + 1
    bench_5k = pd.concat([test_df] * repeat_factor, ignore_index=True).iloc[:5000].reset_index(drop=True)
    bench_5k["instrument_id"] = [f"BENCH_{i:05d}" for i in range(len(bench_5k))]

    t_arr0 = time.perf_counter()
    _ = engine.predict_arrays(bench_5k)
    elapsed_arrays_s = time.perf_counter() - t_arr0

    t_res0 = time.perf_counter()
    _ = engine.predict_batch(bench_5k)
    elapsed_schemas_s = time.perf_counter() - t_res0

    return {
        "single_item_samples": n_single,
        "single_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "single_latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "single_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "batch_size": len(bench_5k),
        "vectorized_arrays_seconds": round(elapsed_arrays_s, 4),
        "vectorized_arrays_bonds_per_sec": round(len(bench_5k) / max(elapsed_arrays_s, 1e-6), 1),
        "validated_batch_seconds": round(elapsed_schemas_s, 4),
        "validated_batch_bonds_per_sec": round(len(bench_5k) / max(elapsed_schemas_s, 1e-6), 1),
    }


def run_pipeline(run_tests: bool = True) -> Dict[str, object]:
    """Execute end-to-end generation, training, calibration, optional tests, and benchmarks."""
    t_pipeline_start = time.perf_counter()
    print("=== Yubi Illiquid Asset Valuation & Uncertainty Calibration Pipeline ===")
    print(f"Seed={settings.random_seed} | Python={sys.version.split()[0]} | Platform={platform.platform()}")

    # 1. Generate baseline + stress datasets
    t0 = time.perf_counter()
    df_market, base_curve = generate_market_dataset(
        n_samples=settings.n_synthetic_bonds,
        seed=settings.random_seed,
    )
    df_stress, stress_curve = generate_stress_dataset(
        n_samples=settings.n_stress_bonds,
        seed=999,
        base_curve=base_curve,
    )
    train_df, calib_df, test_df = split_market_data(df_market, seed=settings.random_seed)
    data_gen_seconds = time.perf_counter() - t0

    # 2. Train & calibrate Mondrian CQR engine
    t1 = time.perf_counter()
    engine = IlliquidValuationEngine(
        confidence_level=settings.default_confidence_level,
        min_group_samples=settings.min_mondrian_group_samples,
        random_seed=settings.random_seed,
        curve=base_curve,
    )
    engine.fit(train_df, calib_df)
    model_path = engine.save(settings.model_path)
    train_seconds = time.perf_counter() - t1
    print(f"[1/4] Trained & calibrated CQR engine in {train_seconds:.2f}s -> {model_path}")

    # 3. Run full pytest unit + calibration + API + invariant suite
    pytest_seconds = 0.0
    if run_tests:
        t2 = time.perf_counter()
        exit_code = pytest.main(["-q", "tests"])
        pytest_seconds = time.perf_counter() - t2
        if exit_code != 0:
            raise RuntimeError(f"Pytest invariant/unit suite failed with exit code {exit_code}.")
        print(f"[2/4] All automated pytest unit, API, and invariant tests passed in {pytest_seconds:.2f}s")
    else:
        print("[2/4] Skipped pytest suite during lightweight UI bootstrap")

    # 4. Evaluate out-of-sample test + calibration curve + stress regime
    preds_test = engine.predict_arrays(test_df)
    test_metrics = evaluate_predictions(
        test_df, preds_test, confidence_level=settings.default_confidence_level
    )
    calibration_curve, ece = evaluate_calibration_curve(engine, test_df)

    preds_stress = engine.predict_arrays(df_stress, curve_override=stress_curve)
    stress_metrics = evaluate_predictions(
        df_stress, preds_stress, confidence_level=settings.default_confidence_level
    )
    width_distributions = _summarize_width_distributions(
        preds_test["liquidity_tier"], preds_test["uncertainty_width_bps"]
    )
    print(
        f"[3/4] Held-out Coverage={test_metrics['empirical_coverage']:.2%}, "
        f"ECE={ece:.4f}, Stress Coverage={stress_metrics['empirical_coverage']:.2%}"
    )

    # 5. Latency & vectorized throughput benchmarks
    perf_metrics = _run_latency_and_throughput_benchmark(engine, test_df)
    total_seconds = time.perf_counter() - t_pipeline_start
    print(
        f"[4/4] Single p50/p95/p99={perf_metrics['single_latency_p50_ms']}/"
        f"{perf_metrics['single_latency_p95_ms']}/{perf_metrics['single_latency_p99_ms']} ms | "
        f"Batch Throughput={perf_metrics['vectorized_arrays_bonds_per_sec']} bonds/sec"
    )

    report: Dict[str, object] = {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "random_seed": settings.random_seed,
            "n_market_bonds": settings.n_synthetic_bonds,
            "n_stress_bonds": settings.n_stress_bonds,
            "splits": {"train": len(train_df), "calib": len(calib_df), "test": len(test_df)},
        },
        "timings_seconds": {
            "data_generation": round(data_gen_seconds, 3),
            "train_and_calibrate": round(train_seconds, 3),
            "pytest_suite": round(pytest_seconds, 3),
            "total_pipeline": round(total_seconds, 3),
        },
        "calibration_summary": {
            "default_confidence_level": engine.confidence_level,
            "global_quantile_bps": round(engine.global_quantile_, 4),
            "mondrian_quantiles_bps": {
                k: round(v, 4) for k, v in engine.mondrian_quantiles_.items()
            },
            "expected_calibration_error": round(ece, 6),
            "calibration_curve": calibration_curve,
        },
        "test_metrics": test_metrics,
        "stress_metrics": stress_metrics,
        "width_distributions_by_tier": width_distributions,
        "performance_benchmark": perf_metrics,
    }

    report_path = settings.benchmark_report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark report -> {report_path} (Total time: {total_seconds:.2f}s)")
    return report


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:
        print(f"PIPELINE FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
