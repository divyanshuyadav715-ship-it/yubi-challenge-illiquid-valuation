"""Cache backend abstraction with Redis and zero-crash in-memory LRU+TTL fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Optional, Tuple

import redis

from src.domain.schemas import BondInstrument

logger = logging.getLogger(__name__)


class CacheBackend(ABC):
    """Abstract interface for valuation and yield-curve caches."""

    backend_type: str = "abstract"

    @abstractmethod
    def get(self, key: str) -> Optional[str]:
        """Fetch serialized JSON string if present and unexpired."""

    @abstractmethod
    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        """Store serialized JSON string with TTL."""

    @abstractmethod
    def size(self) -> int:
        """Return approximate number of cached entries."""

    def close(self) -> None:
        """Clean up backend connections."""


class InMemoryTTLCache(CacheBackend):
    """Thread-safe in-memory LRU cache with per-entry TTL expiration."""

    backend_type = "in_memory"

    def __init__(self, max_size: int = 10000) -> None:
        self._max_size = max(1, int(max_size))
        self._lock = threading.RLock()
        self._store: OrderedDict[str, Tuple[float, str]] = OrderedDict()

    def get(self, key: str) -> Optional[str]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, val = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return val

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        expires_at = time.monotonic() + max(1, int(ttl_seconds))
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def size(self) -> int:
        with self._lock:
            return len(self._store)


class RedisCacheBackend(CacheBackend):
    """Redis-backed cache with graceful degradation on transient connection failures."""

    backend_type = "redis"

    def __init__(self, redis_url: str, fallback: Optional[CacheBackend] = None) -> None:
        self._client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        self._client.ping()
        self._fallback = fallback or InMemoryTTLCache()

    def get(self, key: str) -> Optional[str]:
        try:
            val = self._client.get(key)
            if val is not None:
                return str(val)
            return None
        except Exception as exc:  # pragma: no cover - runtime safety guard
            logger.warning("Redis GET failed (%s); consulting in-memory fallback.", exc)
            return self._fallback.get(key)

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        try:
            self._client.setex(key, max(1, int(ttl_seconds)), value)
        except Exception as exc:  # pragma: no cover - runtime safety guard
            logger.warning("Redis SETEX failed (%s); writing to in-memory fallback.", exc)
            self._fallback.set(key, value, ttl_seconds)

    def size(self) -> int:
        try:
            return int(self._client.dbsize())
        except Exception:
            return self._fallback.size()

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


def build_cache_backend(
    redis_url: Optional[str],
    max_size: int = 10000,
) -> CacheBackend:
    """Create Redis cache when reachable, otherwise return in-memory LRU+TTL cache."""
    in_mem = InMemoryTTLCache(max_size=max_size)
    if not redis_url:
        return in_mem
    try:
        return RedisCacheBackend(redis_url=redis_url, fallback=in_mem)
    except Exception as exc:
        logger.warning(
            "Redis unavailable at '%s' (%s). Falling back to InMemoryTTLCache.",
            redis_url,
            exc,
        )
        return in_mem


def compute_valuation_cache_key(instrument: BondInstrument, confidence_level: float) -> str:
    """Canonical SHA-256 cache key of rounded pricing attributes + confidence level.

    Excludes instrument_id so identical financial terms share cached valuations while callers
    re-bind the requesting instrument_id safely.
    """
    canonical: dict[str, Any] = {
        "face_value": round(instrument.face_value, 6),
        "coupon_rate": round(instrument.coupon_rate, 6),
        "coupon_freq": int(instrument.coupon_freq),
        "years_to_maturity": round(instrument.years_to_maturity, 6),
        "credit_rating_notch": int(instrument.credit_rating_notch),
        "sector": instrument.sector,
        "issue_size_mm": round(instrument.issue_size_mm, 4),
        "days_since_last_trade": int(instrument.days_since_last_trade),
        "bid_ask_proxy_bps": round(instrument.bid_ask_proxy_bps, 4),
        "liquidity_tier": instrument.liquidity_tier,
        "comparable_liquid_spread_bps": round(instrument.comparable_liquid_spread_bps, 4),
        "comparable_distance": round(instrument.comparable_distance, 6),
        "market_volatility_regime": round(instrument.market_volatility_regime, 6),
        "confidence_level": round(float(confidence_level), 6),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "val:" + hashlib.sha256(encoded).hexdigest()


def compute_curve_cache_key(curve_dict: dict[str, float], maturity: float) -> str:
    """Canonical SHA-256 cache key for Nelson-Siegel risk-free benchmark curve lookups."""
    canonical = {
        "beta0": round(curve_dict["beta0"], 8),
        "beta1": round(curve_dict["beta1"], 8),
        "beta2": round(curve_dict["beta2"], 8),
        "tau": round(curve_dict["tau"], 8),
        "maturity": round(float(maturity), 6),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "curve:" + hashlib.sha256(encoded).hexdigest()
