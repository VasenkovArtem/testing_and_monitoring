import time
from typing import Iterable

import pandas as pd
import psutil
from prometheus_client import Counter, Gauge, Histogram

# Request-level technical metrics
REQUESTS_TOTAL = Counter(
    'st25__service_requests_total',
    'Total number of HTTP requests',
    ['method', 'path', 'status_code'],
)
REQUEST_DURATION_SECONDS = Histogram(
    'st25__service_request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'path'],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
ERRORS_TOTAL = Counter(
    'st25__service_errors_total',
    'Total number of HTTP error responses',
    ['path', 'status_code'],
)

# Resource metrics
PROCESS_MEMORY_RSS_BYTES = Gauge(
    'st25__service_process_memory_rss_bytes',
    'Resident memory size in bytes',
)
PROCESS_CPU_PERCENT = Gauge(
    'st25__service_process_cpu_percent',
    'CPU usage percent for current process',
)

# Input preprocessing and feature statistics
PREPROCESS_DURATION_SECONDS = Histogram(
    'st25__service_preprocess_duration_seconds',
    'Data preprocessing duration in seconds',
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
MISSING_REQUIRED_FEATURES_TOTAL = Counter(
    'st25__service_missing_required_features_total',
    'Count of missing required features in incoming requests',
    ['feature'],
)
INPUT_NUMERIC_FEATURE_VALUE = Histogram(
    'st25__service_input_numeric_feature_value',
    'Observed numeric feature values from incoming requests',
    ['feature'],
    buckets=(-1, 0, 1, 10, 50, 100, 1000, 10000, 100000, 1000000),
)
INPUT_CATEGORICAL_FEATURE_TOTAL = Counter(
    'st25__service_input_categorical_feature_total',
    'Observed categorical feature values from incoming requests',
    ['feature', 'value'],
)

# Model metrics
INFERENCE_DURATION_SECONDS = Histogram(
    'st25__service_inference_duration_seconds',
    'Model inference duration in seconds',
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
MODEL_PROBABILITY = Histogram(
    'st25__service_model_probability',
    'Predicted positive-class probabilities',
    buckets=(0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
)
MODEL_PREDICTION_TOTAL = Counter(
    'st25__service_model_prediction_total',
    'Prediction counts by predicted class',
    ['prediction'],
)

# Model lifecycle and production metadata
MODEL_UPDATE_TOTAL = Counter(
    'st25__service_model_update_total',
    'Model update attempts',
    ['source', 'status'],
)
PROD_MODEL_INFO = Gauge(
    'st25__service_prod_model_info',
    'Current model in production (run_id + model_type)',
    ['run_id', 'model_type'],
)
PROD_MODEL_FEATURE_INFO = Gauge(
    'st25__service_prod_model_feature_info',
    'Features required by the current production model',
    ['run_id', 'feature'],
)

_PROCESS = psutil.Process()
_CURRENT_MODEL_LABELS: tuple[str, str] | None = None
_CURRENT_FEATURE_LABELS: set[tuple[str, str]] = set()


def track_request_duration(method: str, path: str, status_code: int, duration_s: float) -> None:
    REQUESTS_TOTAL.labels(method=method, path=path, status_code=str(status_code)).inc()
    REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration_s)
    if status_code >= 400:
        ERRORS_TOTAL.labels(path=path, status_code=str(status_code)).inc()


def update_system_metrics() -> None:
    PROCESS_MEMORY_RSS_BYTES.set(_PROCESS.memory_info().rss)
    PROCESS_CPU_PERCENT.set(_PROCESS.cpu_percent(interval=None))


def observe_feature_values(df: pd.DataFrame) -> None:
    if df.empty:
        return
    row = df.iloc[0]
    for feature, value in row.items():
        if pd.isna(value):
            continue
        if isinstance(value, (int, float)):
            INPUT_NUMERIC_FEATURE_VALUE.labels(feature=feature).observe(float(value))
            continue
        safe_value = str(value)
        if len(safe_value) > 64:
            safe_value = safe_value[:64]
        INPUT_CATEGORICAL_FEATURE_TOTAL.labels(feature=feature, value=safe_value).inc()


def mark_missing_features(missing_features: Iterable[str]) -> None:
    for feature in missing_features:
        MISSING_REQUIRED_FEATURES_TOTAL.labels(feature=feature).inc()


def set_prod_model_metadata(run_id: str, model: object, features: Iterable[str]) -> None:
    global _CURRENT_MODEL_LABELS, _CURRENT_FEATURE_LABELS

    model_type = type(model).__name__
    new_model_labels = (run_id, model_type)
    if _CURRENT_MODEL_LABELS and _CURRENT_MODEL_LABELS != new_model_labels:
        PROD_MODEL_INFO.labels(
            run_id=_CURRENT_MODEL_LABELS[0],
            model_type=_CURRENT_MODEL_LABELS[1],
        ).set(0)
    PROD_MODEL_INFO.labels(run_id=run_id, model_type=model_type).set(1)
    _CURRENT_MODEL_LABELS = new_model_labels

    new_feature_labels = {(run_id, feature) for feature in features}
    for old_run_id, old_feature in _CURRENT_FEATURE_LABELS - new_feature_labels:
        PROD_MODEL_FEATURE_INFO.labels(run_id=old_run_id, feature=old_feature).set(0)
    for new_run_id, new_feature in new_feature_labels:
        PROD_MODEL_FEATURE_INFO.labels(run_id=new_run_id, feature=new_feature).set(1)
    _CURRENT_FEATURE_LABELS = new_feature_labels


def now() -> float:
    return time.perf_counter()
