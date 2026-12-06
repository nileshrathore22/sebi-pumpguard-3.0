"""Redis cache-aside helper with TTL and graceful degradation."""

from __future__ import annotations

import json
from typing import Any

import redis

from app.core.config import settings
from app.core.logging import logger


class CacheClient:
    """Cache-aside wrapper over Redis for precomputed anomaly scores."""

    def __init__(
        self,
        redis_url: str | None = None,
        ttl_seconds: int | None = None,
        client: Any | None = None,
    ):
        self.redis_url = redis_url or settings.REDIS_URL
        self.ttl_seconds = ttl_seconds or settings.REDIS_CACHE_TTL_SECONDS
        self._client = client
        self._disabled = False

    def _get_client(self) -> Any | None:
        if self._disabled:
            return None
        if self._client is not None:
            return self._client
        try:
            self._client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            self._client.ping()
            return self._client
        except Exception as exc:
            logger.debug(f"Redis unavailable, operating without cache: {exc}")
            self._client = None
            return None

    @staticmethod
    def score_key(symbol: str) -> str:
        """Canonical cache key format: score:{SYMBOL} (short ticker without suffix if standard)."""
        short = symbol.split(".")[0].upper()
        return f"score:{short}"

    def get_json(self, key: str) -> dict[str, Any] | None:
        """Fetches JSON payload from Redis; returns None on miss or error."""
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = client.get(key)
            if raw:
                loaded = json.loads(raw)
                return loaded if isinstance(loaded, dict) else None
        except Exception as exc:
            logger.debug(f"Redis GET failed for {key}: {exc}")
        return None

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        """Stores JSON payload in Redis with TTL."""
        client = self._get_client()
        if client is None:
            return False
        try:
            ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
            client.setex(key, ttl, json.dumps(value, default=str))
            return True
        except Exception as exc:
            logger.debug(f"Redis SETEX failed for {key}: {exc}")
            return False

    def delete(self, key: str) -> None:
        """Invalidates a cached entry."""
        client = self._get_client()
        if client is None:
            return
        try:
            client.delete(key)
        except Exception as exc:
            logger.debug(f"Redis DELETE failed for {key}: {exc}")


cache_client = CacheClient()
