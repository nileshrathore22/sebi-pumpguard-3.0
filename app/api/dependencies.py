"""FastAPI dependencies for database sessions, admin auth, and rate limiting."""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request, status

from app.core.config import settings


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter (60s window)."""

    def __init__(self, max_requests_per_minute: int | None = None):
        self.max_requests = max_requests_per_minute or settings.RATE_LIMIT_PER_MINUTE
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        self._hits.clear()

    def check(self, client_key: str, limit_override: int | None = None) -> None:
        now = time.monotonic()
        limit = limit_override if limit_override is not None else self.max_requests
        bucket = self._hits[client_key]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for backtest endpoint. Please retry later.",
            )
        bucket.append(now)


rate_limiter = SlidingWindowRateLimiter()


def verify_admin_key(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")) -> str:
    """Validates the admin API key on protected evaluation endpoints."""
    if not x_admin_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Admin-Key header.",
        )
    if x_admin_key != settings.ADMIN_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid admin API key.",
        )
    return x_admin_key


def enforce_backtest_rate_limit(request: Request) -> None:
    """Enforces per-client rate limiting on POST /evaluate/backtest."""
    client_host = request.client.host if request.client else "unknown"
    rate_limiter.check(f"backtest:{client_host}")
