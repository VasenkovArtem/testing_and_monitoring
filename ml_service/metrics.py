import os

import psutil
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    make_asgi_app,
)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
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
        10.0,
    ),
)

ERROR_COUNT = Counter(
    "http_errors_total",
    "Total HTTP errors by type",
    ["method", "endpoint", "error_type"],
)

CPU_USAGE = Gauge(
    "process_cpu_usage_percent",
    "Current process CPU usage percent",
)

MEMORY_USAGE = Gauge(
    "process_memory_usage_bytes",
    "Current process memory usage in bytes",
)


PREPROCESSING_TIME = Histogram(
    "preprocessing_duration_seconds",
    "Time spent preprocessing input data",
    buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)

FEATURE_VALUES = Histogram(
    "feature_values",
    "Distribution of numeric feature values",
    ["feature"],
    buckets=(0, 1, 5, 10, 20, 50, 100, 500, 1000, 5000, 10000, 50000, 100000),
)


INFERENCE_TIME = Histogram(
    "inference_duration_seconds",
    "Time spent on model inference",
    buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

PREDICTION_VALUE = Counter(
    "predictions_total",
    "Total predictions by class",
    ["prediction"],
)

PREDICTION_PROBABILITY = Histogram(
    "prediction_probability",
    "Distribution of prediction probabilities",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)


MODEL_INFO = Gauge(
    "model_info",
    "Information about the currently loaded model",
    ["run_id", "model_type", "features"],
)

MODEL_UPDATE_COUNTER = Counter(
    "model_updates_total",
    "Number of model updates",
)


def track_resources():
    process = psutil.Process(os.getpid())
    CPU_USAGE.set(process.cpu_percent(interval=None))
    MEMORY_USAGE.set(process.memory_info().rss)


def get_metrics_app():
    return make_asgi_app()
