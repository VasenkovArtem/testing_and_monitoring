"""
Uvicorn entrypoint.

Keep this file small so the service logic lives in the `ml_service` package.
"""

import logging

logging.basicConfig(level=logging.INFO)

from ml_service.app import app  # noqa: F401
from ml_service.metrics import get_metrics_app

# Mount prometheus metrics endpoint
app.mount("/metrics", get_metrics_app())
