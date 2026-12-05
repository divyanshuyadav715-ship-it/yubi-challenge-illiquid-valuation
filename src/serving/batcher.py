"""Async dynamic micro-batching scheduler with thread-offloaded inference and telemetry."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass
import json
import time
from typing import Deque, Dict, List, Optional

import numpy as np

from src.domain.schemas import BondInstrument, ValuationResult
from src.models.cqr_engine import IlliquidValuationEngine
from src.serving.cache import CacheBackend, compute_valuation_cache_key


@dataclass
class _BatchRequest:
    instrument: BondInstrument
    confidence_level: float
    cache_key: str
    enqueued_at: float
    future: asyncio.Future[ValuationResult]


class DynamicMicroBatcher:
    """Coalesces concurrent inference requests into vectorized micro-batches."""

    def __init__(
        self,
        engine: IlliquidValuationEngine,
        cache: CacheBackend,
        batch_window_ms: float = 8.0,
        max_batch_size: int = 64,
        cache_ttl_seconds: int = 300,
    ) -> None:
        self.engine = engine
        self.cache = cache
        self.batch_window_sec = max(0.0005, float(batch_window_ms) / 1000.0)
        self.max_batch_size = max(1, int(max_batch_size))
        self.cache_ttl_seconds = max(1, int(cache_ttl_seconds))

        self._queue: Optional[asyncio.Queue[_BatchRequest]] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._inflight_tasks: set[asyncio.Task[None]] = set()
        self._concurrency_sem: Optional[asyncio.Semaphore] = None
        self._running = False

        # Telemetry
        self.total_requests: int = 0
        self.cache_hits: int = 0
        self.batches_executed: int = 0
        self.total_batched_items: int = 0
        self._latencies_ms: Deque[float] = deque(maxlen=2000)

    async def start(self) -> None:
        """Start background micro-batch worker inside the active asyncio event loop."""
        if self._running:
            return
        self._queue = asyncio.Queue()
        self._concurrency_sem = asyncio.Semaphore(4)
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        """Stop background micro-batch worker cleanly."""
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        if self._inflight_tasks:
            await asyncio.gather(*list(self._inflight_tasks), return_exceptions=True)
            self._inflight_tasks.clear()
        if self._queue is not None:
            while not self._queue.empty():
                req = self._queue.get_nowait()
                if not req.future.done():
                    req.future.set_exception(RuntimeError("Micro-batcher shut down before completion."))
            self._queue = None

    def record_direct_batch(self, n_items: int, cache_hits: int, elapsed_ms: float) -> None:
        """Record telemetry from direct vectorized batch endpoint calls."""
        self.total_requests += n_items
        self.cache_hits += cache_hits
        if n_items > cache_hits:
            self.batches_executed += 1
            self.total_batched_items += n_items - cache_hits
        self._latencies_ms.append(elapsed_ms)

    def _try_cache_hit(
        self,
        cache_key: str,
        instrument_id: str,
    ) -> Optional[ValuationResult]:
        cached_json = self.cache.get(cache_key)
        if cached_json is None:
            return None
        payload = json.loads(cached_json)
        payload["instrument_id"] = instrument_id
        return ValuationResult.model_validate(payload)

    async def submit(
        self,
        instrument: BondInstrument,
        confidence_level: Optional[float] = None,
    ) -> ValuationResult:
        """Submit a single valuation request through cache and dynamic micro-batching."""
        t0 = time.perf_counter()
        conf = float(confidence_level if confidence_level is not None else self.engine.confidence_level)
        cache_key = compute_valuation_cache_key(instrument, conf)

        self.total_requests += 1
        cached = self._try_cache_hit(cache_key, instrument.instrument_id)
        if cached is not None:
            self.cache_hits += 1
            self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return cached

        if not self._running or self._queue is None:
            # Fallback if called without lifespan startup
            result = await asyncio.to_thread(self.engine.predict_one, instrument, conf)
            self.batches_executed += 1
            self.total_batched_items += 1
            self.cache.set(cache_key, result.model_dump_json(), self.cache_ttl_seconds)
            self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return result

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[ValuationResult] = loop.create_future()
        await self._queue.put(
            _BatchRequest(
                instrument=instrument,
                confidence_level=conf,
                cache_key=cache_key,
                enqueued_at=t0,
                future=fut,
            )
        )
        return await fut

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while self._running:
            first = await self._queue.get()
            batch: List[_BatchRequest] = [first]
            deadline = time.monotonic() + self.batch_window_sec

            while len(batch) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except asyncio.TimeoutError:
                    break

            task = asyncio.create_task(self._execute_batch_guarded(batch))
            self._inflight_tasks.add(task)
            task.add_done_callback(self._inflight_tasks.discard)

    async def _execute_batch_guarded(self, batch: List[_BatchRequest]) -> None:
        assert self._concurrency_sem is not None
        async with self._concurrency_sem:
            await self._execute_batch(batch)

    async def _execute_batch(self, batch: List[_BatchRequest]) -> None:
        grouped: Dict[float, List[_BatchRequest]] = defaultdict(list)
        for req in batch:
            grouped[round(req.confidence_level, 6)].append(req)

        for conf, sub_batch in grouped.items():
            instruments = [req.instrument for req in sub_batch]
            try:
                results = await asyncio.to_thread(
                    self.engine.predict_batch,
                    instruments,
                    conf,
                )
                if len(results) != len(sub_batch):
                    raise RuntimeError(
                        f"Batch size mismatch: expected {len(sub_batch)}, got {len(results)}"
                    )
                self.batches_executed += 1
                self.total_batched_items += len(sub_batch)
                now = time.perf_counter()

                for req, res in zip(sub_batch, results):
                    if res.instrument_id != req.instrument.instrument_id:
                        raise RuntimeError(
                            f"Instrument ID mismatch: expected {req.instrument.instrument_id}, got {res.instrument_id}"
                        )
                    self.cache.set(req.cache_key, res.model_dump_json(), self.cache_ttl_seconds)
                    self._latencies_ms.append((now - req.enqueued_at) * 1000.0)
                    if not req.future.done():
                        req.future.set_result(res)
            except Exception as exc:  # pragma: no cover - defensive failure propagation
                for req in sub_batch:
                    if not req.future.done():
                        req.future.set_exception(exc)

    def get_metrics(self) -> dict:
        """Return live telemetry dictionary."""
        lat = np.array(self._latencies_ms, dtype=np.float64)
        hit_rate = self.cache_hits / self.total_requests if self.total_requests > 0 else 0.0
        avg_batch = (
            self.total_batched_items / self.batches_executed
            if self.batches_executed > 0
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(hit_rate, 4),
            "cache_entries": self.cache.size(),
            "cache_backend_type": self.cache.backend_type,
            "batches_executed": self.batches_executed,
            "avg_batch_size": round(avg_batch, 3),
            "latency_ms": {
                "p50": round(float(np.percentile(lat, 50)), 3) if len(lat) else 0.0,
                "p95": round(float(np.percentile(lat, 95)), 3) if len(lat) else 0.0,
                "p99": round(float(np.percentile(lat, 99)), 3) if len(lat) else 0.0,
            },
        }
