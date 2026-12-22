"""Lightweight sliding-window IP rate limiting middleware for API endpoints."""

from collections import deque
import time

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class SlidingWindowRateLimiter(BaseHTTPMiddleware):
    """Enforce per-IP sliding-window limits with stricter caps on auth & AI routes."""

    def __init__(
        self,
        app,
        *,
        general_limit_per_min: int = 120,
        auth_limit_per_min: int = 30,
        enabled: bool = True,
    ) -> None:
        super().__init__(app)
        self.general_limit = max(1, int(general_limit_per_min))
        self.auth_limit = max(1, int(auth_limit_per_min))
        self.enabled = enabled
        self.window_seconds = 60.0
        self._buckets: dict[str, deque[float]] = {}

    @staticmethod
    def _client_ip(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next):
        if not self.enabled or request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path
        if path in {"/health", "/api/v1/health", "/docs", "/openapi.json"}:
            return await call_next(request)

        is_sensitive = path.startswith("/api/v1/auth/") or path.endswith("/upload") or path.endswith("/upload-csv")
        limit = self.auth_limit if is_sensitive else self.general_limit
        bucket_key = f"{self._client_ip(request)}:{'auth' if is_sensitive else 'api'}"

        now = time.monotonic()
        cutoff = now - self.window_seconds
        dq = self._buckets.setdefault(bucket_key, deque())
        while dq and dq[0] <= cutoff:
            dq.popleft()

        if len(dq) >= limit:
            retry_after = max(1, int(self.window_seconds - (now - dq[0])))
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(retry_after)},
                content={
                    "detail": (
                        "Too many requests from this IP address. "
                        f"Please retry in {retry_after} second(s)."
                    )
                },
            )

        dq.append(now)
        return await call_next(request)
