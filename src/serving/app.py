"""Async FastAPI valuation & uncertainty calibration inference service."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
import time
from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from src.config import settings
from src.domain.schemas import BondInstrument, ValuationResult
from src.models.cqr_engine import IlliquidValuationEngine
from src.models.train import train_and_evaluate
from src.serving.batcher import DynamicMicroBatcher
from src.serving.cache import build_cache_backend, compute_valuation_cache_key


def _load_or_bootstrap_engine() -> IlliquidValuationEngine:
    if settings.model_path.exists():
        return IlliquidValuationEngine.load(settings.model_path)
    train_and_evaluate()
    return IlliquidValuationEngine.load(settings.model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once at startup, initialize cache + micro-batcher, clean up on exit."""
    engine = await asyncio.to_thread(_load_or_bootstrap_engine)
    cache = build_cache_backend(redis_url=settings.redis_url, max_size=settings.cache_max_size)
    batcher = DynamicMicroBatcher(
        engine=engine,
        cache=cache,
        batch_window_ms=settings.batch_window_ms,
        max_batch_size=settings.max_batch_size,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
    await batcher.start()

    app.state.engine = engine
    app.state.cache = cache
    app.state.batcher = batcher
    try:
        yield
    finally:
        await batcher.stop()
        cache.close()


app = FastAPI(
    title="Yubi Illiquid Bond Valuation & Conformal Calibration API",
    version="0.1.0",
    lifespan=lifespan,
)


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, Exception):
        return str(val)
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return clean HTTP 422 JSON even when input payloads contain non-JSON NaN/Inf floats."""
    sanitized = _sanitize_json_value(exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(sanitized)},
    )


@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    """Redirect browser root visits directly to interactive Swagger UI."""
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health(request: Request) -> dict:
    """Service liveness and readiness probe."""
    engine: Optional[IlliquidValuationEngine] = getattr(request.app.state, "engine", None)
    cache = getattr(request.app.state, "cache", None)
    return {
        "status": "ok" if (engine is not None and engine.is_fitted_) else "degraded",
        "model_loaded": bool(engine is not None and engine.is_fitted_),
        "cache_backend_type": cache.backend_type if cache is not None else "uninitialized",
    }


@app.get("/v1/metrics")
async def metrics(request: Request) -> dict:
    """Return runtime inference telemetry and Mondrian calibration summary."""
    engine: IlliquidValuationEngine = request.app.state.engine
    batcher: DynamicMicroBatcher = request.app.state.batcher
    telemetry = batcher.get_metrics()
    telemetry["calibration_summary"] = {
        "default_confidence_level": engine.confidence_level,
        "global_quantile_bps": round(engine.global_quantile_, 4),
        "mondrian_quantiles_bps": {
            tier: round(val, 4) for tier, val in engine.mondrian_quantiles_.items()
        },
    }
    return telemetry


@app.post("/v1/valuate", response_model=ValuationResult)
async def valuate_single(
    instrument: BondInstrument,
    request: Request,
    confidence_level: Optional[float] = Query(default=None, gt=0.0, lt=1.0),
) -> ValuationResult:
    """Valuate a single BondInstrument via cache + async dynamic micro-batching."""
    batcher: DynamicMicroBatcher = request.app.state.batcher
    return await batcher.submit(instrument, confidence_level=confidence_level)


@app.post("/v1/valuate/batch", response_model=List[ValuationResult])
async def valuate_batch(
    instruments: List[BondInstrument],
    request: Request,
    confidence_level: Optional[float] = Query(default=None, gt=0.0, lt=1.0),
) -> List[ValuationResult]:
    """Vectorized batch valuation for up to 5,000 BondInstruments per request."""
    if not instruments:
        raise HTTPException(status_code=422, detail="Batch must contain at least 1 BondInstrument.")
    if len(instruments) > settings.max_api_batch_items:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size {len(instruments)} exceeds limit of {settings.max_api_batch_items}.",
        )

    t0 = time.perf_counter()
    engine: IlliquidValuationEngine = request.app.state.engine
    cache = request.app.state.cache
    batcher: DynamicMicroBatcher = request.app.state.batcher
    conf = float(confidence_level if confidence_level is not None else engine.confidence_level)

    results: List[Optional[ValuationResult]] = [None] * len(instruments)
    miss_indices: List[int] = []
    miss_items: List[BondInstrument] = []
    miss_keys: List[str] = []

    for idx, inst in enumerate(instruments):
        key = compute_valuation_cache_key(inst, conf)
        cached_json = cache.get(key)
        if cached_json is not None:
            payload = json.loads(cached_json)
            payload["instrument_id"] = inst.instrument_id
            results[idx] = ValuationResult.model_validate(payload)
        else:
            miss_indices.append(idx)
            miss_items.append(inst)
            miss_keys.append(key)

    cache_hits = len(instruments) - len(miss_items)
    if miss_items:
        computed = await asyncio.to_thread(engine.predict_batch, miss_items, conf)
        for idx, key, res in zip(miss_indices, miss_keys, computed):
            cache.set(key, res.model_dump_json(), settings.cache_ttl_seconds)
            results[idx] = res

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    batcher.record_direct_batch(n_items=len(instruments), cache_hits=cache_hits, elapsed_ms=elapsed_ms)
    return [r for r in results if r is not None]
