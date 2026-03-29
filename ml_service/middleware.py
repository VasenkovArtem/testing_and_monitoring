from __future__ import annotations

import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from ml_service.metrics import HTTP_REQUESTS_TOTAL, HTTP_RESPONSES_TOTAL, REQUEST_LATENCY_SECONDS


def _normalize_path(path: str) -> str:
    if path.rstrip('/') in ('', '/'):
        return '/'
    for p in ('/predict', '/updateModel', '/health', '/metrics'):
        if path.rstrip('/').endswith(p) or path == p:
            return p
    return path.split('?')[0][:64]


class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        method = request.method
        path = _normalize_path(request.url.path)
        HTTP_REQUESTS_TOTAL.labels(method=method, endpoint=path).inc()
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed = time.perf_counter() - t0
            REQUEST_LATENCY_SECONDS.labels(method=method, endpoint=path).observe(elapsed)
            HTTP_RESPONSES_TOTAL.labels(endpoint=path, status_code='500').inc()
            raise
        elapsed = time.perf_counter() - t0
        REQUEST_LATENCY_SECONDS.labels(method=method, endpoint=path).observe(elapsed)
        code = str(response.status_code)
        HTTP_RESPONSES_TOTAL.labels(endpoint=path, status_code=code).inc()
        return response
