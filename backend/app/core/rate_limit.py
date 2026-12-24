"""Lightweight in-memory sliding-window rate limiter for CPU-heavy endpoints."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Thread-safe per-client, per-bucket sliding-window rate limiter."""

    def __init__(self, enabled: bool = True, window_seconds: float = 60.0) -> None:
        self._enabled = enabled
        self._window_seconds = window_seconds
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, client_key: str, bucket: str, max_requests: int) -> int:
        """Record a request and return Retry-After seconds (>0) if limit exceeded."""
        if not self._enabled or max_requests <= 0:
            return 0

        now = time.monotonic()
        cutoff = now - self._window_seconds
        key = (client_key, bucket)

        with self._lock:
            # Periodically prune stale buckets if map grows large.
            if len(self._hits) > 512:
                stale_keys = [
                    k for k, timestamps in self._hits.items()
                    if not timestamps or timestamps[-1] <= cutoff
                ]
                for stale_key in stale_keys:
                    del self._hits[stale_key]

            timestamps = self._hits.setdefault(key, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= max_requests:
                retry_after = max(1, int(self._window_seconds - (now - timestamps[0])) + 1)
                return retry_after

            timestamps.append(now)
            return 0


_limiter = SlidingWindowRateLimiter(enabled=True, window_seconds=60.0)


def get_rate_limiter() -> SlidingWindowRateLimiter:
    return _limiter


def make_rate_limit_dependency(
    bucket: str,
    limit_getter: Callable[[], int],
    enabled_getter: Callable[[], bool],
):
    """Build a FastAPI dependency enforcing a per-IP request limit."""

    def _enforce(request: Request) -> None:
        if not enabled_getter():
            return
        client_host = request.client.host if request.client else "unknown"
        retry_after = get_rate_limiter().check(
            client_key=client_host,
            bucket=bucket,
            max_requests=limit_getter(),
        )
        if retry_after > 0:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please wait a moment and try again.",
                headers={"Retry-After": str(retry_after)},
            )

    return _enforce
