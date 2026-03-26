from __future__ import annotations

from typing import Iterable

try:
    from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
except ModuleNotFoundError:  # pragma: no cover - fallback for limited runtime images
    Counter = Gauge = Histogram = None
    make_asgi_app = None

NUMERIC_FEATURES = {
    'age',
    'fnlwgt',
    'education.num',
    'capital.gain',
    'capital.loss',
    'hours.per.week',
}

class _NoopMetric:
    def labels(self, **_kwargs):
        return self

    def inc(self, *_args, **_kwargs):
        return None

    def observe(self, *_args, **_kwargs):
        return None

    def set(self, *_args, **_kwargs):
        return None

    def clear(self):
        return None


if Counter is None:
    REQUESTS_TOTAL = _NoopMetric()
    RESPONSES_TOTAL = _NoopMetric()
    REQUEST_LATENCY_SECONDS = _NoopMetric()
    PREPROCESS_LATENCY_SECONDS = _NoopMetric()
    INFERENCE_LATENCY_SECONDS = _NoopMetric()
    MODEL_UPDATES_TOTAL = _NoopMetric()
    MODEL_INFO = _NoopMetric()
    MODEL_FEATURE_ENABLED = _NoopMetric()
    MODEL_FEATURE_COUNT = _NoopMetric()
    MODEL_PREDICTION_TOTAL = _NoopMetric()
    MODEL_PROBABILITY = _NoopMetric()
    FEATURE_PRESENT_TOTAL = _NoopMetric()
    FEATURE_NUMERIC_VALUE = _NoopMetric()
    DRIFT_REPORT_TOTAL = _NoopMetric()
    DRIFT_BUFFER_SIZE = _NoopMetric()
else:
    REQUESTS_TOTAL = Counter(
        'ml_service_requests_total',
        'Total number of requests',
        labelnames=('method', 'path'),
    )
    RESPONSES_TOTAL = Counter(
        'ml_service_responses_total',
        'Total number of responses grouped by status code',
        labelnames=('method', 'path', 'status_code'),
    )
    REQUEST_LATENCY_SECONDS = Histogram(
        'ml_service_request_latency_seconds',
        'Request latency in seconds',
        labelnames=('method', 'path'),
        buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 2, 5),
    )
    PREPROCESS_LATENCY_SECONDS = Histogram(
        'ml_service_preprocess_latency_seconds',
        'Feature preprocessing latency in seconds',
        buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1),
    )
    INFERENCE_LATENCY_SECONDS = Histogram(
        'ml_service_inference_latency_seconds',
        'Model inference latency in seconds',
        buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5),
    )
    MODEL_UPDATES_TOTAL = Counter(
        'ml_service_model_updates_total',
        'Number of model update attempts',
        labelnames=('status',),
    )
    MODEL_INFO = Gauge(
        'ml_service_model_info',
        'Current model information',
        labelnames=('run_id', 'model_type'),
    )
    MODEL_FEATURE_ENABLED = Gauge(
        'ml_service_model_feature_enabled',
        'Feature required by active model',
        labelnames=('feature',),
    )
    MODEL_FEATURE_COUNT = Gauge(
        'ml_service_model_feature_count',
        'Number of required model features',
    )
    MODEL_PREDICTION_TOTAL = Counter(
        'ml_service_prediction_total',
        'Prediction class counts',
        labelnames=('prediction',),
    )
    MODEL_PROBABILITY = Histogram(
        'ml_service_probability',
        'Predicted positive-class probabilities',
        buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
    )
    FEATURE_PRESENT_TOTAL = Counter(
        'ml_service_feature_present_total',
        'Count of requests where feature value is present',
        labelnames=('feature',),
    )
    FEATURE_NUMERIC_VALUE = Histogram(
        'ml_service_feature_numeric_value',
        'Distribution of numeric feature values',
        labelnames=('feature',),
        buckets=(0, 1, 5, 10, 20, 40, 60, 80, 100, 1_000, 10_000, 100_000, 1_000_000),
    )
    DRIFT_REPORT_TOTAL = Counter(
        'ml_service_drift_report_total',
        'Number of drift report pushes to Evidently',
        labelnames=('status',),
    )
    DRIFT_BUFFER_SIZE = Gauge(
        'ml_service_drift_buffer_size',
        'Current number of records in drift buffer',
    )


def metrics_asgi_app():
    if make_asgi_app is None:
        async def _metrics_unavailable(_scope, receive, send):
            await receive()
            await send({
                'type': 'http.response.start',
                'status': 200,
                'headers': [(b'content-type', b'text/plain; charset=utf-8')],
            })
            await send({
                'type': 'http.response.body',
                'body': b'prometheus_client is not installed\n',
            })

        return _metrics_unavailable
    return make_asgi_app()


def set_model_metadata(run_id: str | None, model_type: str | None, features: Iterable[str]) -> None:
    MODEL_INFO.clear()
    MODEL_FEATURE_ENABLED.clear()

    if run_id and model_type:
        MODEL_INFO.labels(run_id=run_id, model_type=model_type).set(1)

    feature_list = list(features)
    MODEL_FEATURE_COUNT.set(len(feature_list))
    for feature in feature_list:
        MODEL_FEATURE_ENABLED.labels(feature=feature).set(1)


def observe_feature_stats(payload: dict[str, object], required_features: Iterable[str]) -> None:
    for feature in required_features:
        value = payload.get(feature)
        if value is None:
            continue
        FEATURE_PRESENT_TOTAL.labels(feature=feature).inc()
        if feature in NUMERIC_FEATURES:
            FEATURE_NUMERIC_VALUE.labels(feature=feature).observe(float(value))
