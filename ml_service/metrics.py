from __future__ import annotations

from typing import Iterable

from prometheus_client import Counter, Gauge, Histogram, Info

HTTP_REQUESTS_TOTAL = Counter(
    'ml_http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint'],
)

HTTP_RESPONSES_TOTAL = Counter(
    'ml_http_responses_total',
    'HTTP responses by status class',
    ['endpoint', 'status_code'],
)

REQUEST_LATENCY_SECONDS = Histogram(
    'ml_request_latency_seconds',
    'End-to-end request latency (seconds)',
    ['method', 'endpoint'],
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.075,
        0.1,
        0.25,
        0.5,
        0.75,
        1.0,
        2.5,
        5.0,
        7.5,
        10.0,
        float('inf'),
    ),
)

PREPROCESS_SECONDS = Histogram(
    'ml_preprocess_seconds',
    'Time spent preprocessing input into a DataFrame (seconds)',
    ['endpoint'],
    buckets=(
        0.0005,
        0.001,
        0.0025,
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        float('inf'),
    ),
)

INFERENCE_SECONDS = Histogram(
    'ml_inference_seconds',
    'Model inference time (seconds)',
    ['endpoint'],
    buckets=(
        0.001,
        0.0025,
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        float('inf'),
    ),
)

PREDICTIONS_TOTAL = Counter(
    'ml_predictions_total',
    'Count of predicted class labels',
    ['class_label'],
)

PROBABILITY = Histogram(
    'ml_prediction_probability',
    'Distribution of positive-class probability (values in [0, 1])',
    ['endpoint'],
    buckets=tuple(i / 100 for i in range(0, 101, 5)) + (1.0, float('inf')),
)

MODEL_UPDATES_TOTAL = Counter(
    'ml_model_updates_total',
    'Number of successful model reloads from MLflow',
    ['outcome'],
)

MODEL_INFO = Info('ml_model', 'Metadata of the currently loaded model')

NUMERIC_FEATURES = (
    'age',
    'fnlwgt',
    'education.num',
    'capital.gain',
    'capital.loss',
    'hours.per.week',
)

FEATURE_VALUE = Histogram(
    'ml_input_feature_value',
    'Observed values for numeric input features',
    ['feature'],
    buckets=(
        -1e9,
        -1e6,
        -1e3,
        0,
        1,
        10,
        100,
        1_000,
        10_000,
        100_000,
        1_000_000,
        1e9,
        float('inf'),
    ),
)

PROCESS_CPU_SECONDS = Gauge(
    'ml_process_cpu_seconds_total',
    'Cumulative CPU time of the service process (seconds)',
)

PROCESS_RESIDENT_MEMORY_BYTES = Gauge(
    'ml_process_resident_memory_bytes',
    'Resident set size of the service process (bytes)',
)


def record_feature_values(feature_names: Iterable[str], row: dict[str, object]) -> None:
    for name in feature_names:
        if name not in NUMERIC_FEATURES:
            continue
        key = name.replace('.', '_')
        val = row.get(key)
        if val is None:
            continue
        try:
            v = float(val)
        except (TypeError, ValueError):
            continue
        FEATURE_VALUE.labels(feature=name).observe(v)


def update_process_stats() -> None:
    try:
        import psutil

        p = psutil.Process()
        PROCESS_CPU_SECONDS.set(p.cpu_times().user + p.cpu_times().system)
        PROCESS_RESIDENT_MEMORY_BYTES.set(p.memory_info().rss)
    except Exception:
        pass
