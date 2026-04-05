from __future__ import annotations

from typing import Any

import psutil
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
)

LATENCY_BUCKETS = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
    20.0,
    30.0,
    float('inf'),
)

PROBABILITY_BUCKETS = (
    0.0,
    0.01,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.92,
    0.94,
    0.95,
    0.97,
    0.99,
    0.995,
    0.999,
    1.0,
    float('inf'),
)

NUMERIC_FEATURE_BUCKETS = (
    0.0,
    1.0,
    2.0,
    5.0,
    10.0,
    17.0,
    25.0,
    35.0,
    45.0,
    60.0,
    80.0,
    100.0,
    150.0,
    200.0,
    400.0,
    800.0,
    1500.0,
    3000.0,
    5000.0,
    10000.0,
    50000.0,
    100000.0,
    500000.0,
    1e6,
    float('inf'),
)

http_requests_total = Counter(
    'http_requests_total',
    '',
    ('method', 'endpoint'),
)

http_request_duration_seconds = Histogram(
    'http_request_duration_seconds',
    '',
    ('method', 'endpoint'),
    buckets=LATENCY_BUCKETS,
)

http_errors_total = Counter(
    'http_errors_total',
    '',
    ('method', 'endpoint', 'status_code'),
)

ml_process_cpu_percent = Gauge(
    'ml_process_cpu_percent',
    '',
)

ml_process_resident_memory_bytes = Gauge(
    'ml_process_resident_memory_bytes',
    '',
)

ml_preprocess_duration_seconds = Histogram(
    'ml_preprocess_duration_seconds',
    '',
    ('endpoint',),
    buckets=LATENCY_BUCKETS,
)

ml_numeric_feature_value = Histogram(
    'ml_numeric_feature_value',
    '',
    ('feature_name',),
    buckets=NUMERIC_FEATURE_BUCKETS,
)

ml_inference_duration_seconds = Histogram(
    'ml_inference_duration_seconds',
    '',
    ('endpoint',),
    buckets=LATENCY_BUCKETS,
)

ml_prediction_probability = Histogram(
    'ml_prediction_probability',
    '',
    ('endpoint',),
    buckets=PROBABILITY_BUCKETS,
)

ml_predictions_total = Counter(
    'ml_predictions_total',
    '',
    ('class_label',),
)

ml_active_model = Info(
    'ml_active_model',
    '',
)


def refresh_process_resource_gauges() -> None:
    try:
        proc = psutil.Process()
        with proc.oneshot():
            ml_process_cpu_percent.set(proc.cpu_percent(interval=None))
            ml_process_resident_memory_bytes.set(proc.memory_info().rss)
    except Exception:
        ml_process_cpu_percent.set(0.0)
        ml_process_resident_memory_bytes.set(0.0)


def _model_type_label(model: Any) -> str:
    name = type(model).__name__
    try:
        if name == 'Pipeline' and getattr(model, 'steps', None):
            last_est = model.steps[-1][1]
            return f'{name}/{type(last_est).__name__}'
    except Exception:
        pass
    return name


def set_active_model_info(run_id: str | None, model: Any) -> None:
    if model is None:
        return
    feats = ','.join(str(c) for c in model.feature_names_in_)
    ml_active_model.info(
        {
            'run_id': run_id or '',
            'model_type': _model_type_label(model),
            'features': feats[:4096],
        },
    )


def metrics_response_payload() -> tuple[bytes, str]:
    refresh_process_resource_gauges()
    return generate_latest(), CONTENT_TYPE_LATEST
