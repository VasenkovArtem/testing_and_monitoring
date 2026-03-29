import time
import logging
from typing import Optional, List
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Summary,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

logger = logging.getLogger(__name__)
registry = CollectorRegistry()

# Счётчики запросов
REQUEST_COUNT = Counter(
    'ml_service_requests_total',
    'Total number of requests to ML service',
    ['endpoint', 'method', 'status'],
    registry=registry
)

# Время обработки запросов
REQUEST_DURATION = Histogram(
    'ml_service_request_duration_seconds',
    'Request duration in seconds',
    ['endpoint', 'method'],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=registry
)

# Статистика по кодам ответов
ERROR_COUNT = Counter(
    'ml_service_errors_total',
    'Total number of errors by type',
    ['error_type', 'endpoint'],
    registry=registry
)

# Потребление ресурсов (обновляется периодически)
MEMORY_USAGE = Gauge(
    'ml_service_memory_usage_bytes',
    'Memory usage of the service in bytes',
    registry=registry
)

CPU_USAGE = Gauge(
    'ml_service_cpu_usage_percent',
    'CPU usage of the service in percent',
    registry=registry
)


# Время предобработки данных
PREPROCESSING_DURATION = Histogram(
    'ml_service_preprocessing_duration_seconds',
    'Time spent on data preprocessing',
    buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
    registry=registry
)

# Статистика по значениям фичей (числовые)
FEATURE_STATS = Summary(
    'ml_service_feature_value',
    'Statistics of feature values',
    ['feature_name'],
    registry=registry
)

# Счётчик пропущенных значений в фичах
MISSING_VALUES_COUNT = Counter(
    'ml_service_missing_values_total',
    'Count of missing values in input features',
    ['feature_name'],
    registry=registry
)

# Время инференса модели
INFERENCE_DURATION = Histogram(
    'ml_service_inference_duration_seconds',
    'Time spent on model inference',
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=registry
)

# Статистика по вероятностям предсказаний
PREDICTION_PROBABILITY = Summary(
    'ml_service_prediction_probability',
    'Distribution of prediction probabilities',
    ['prediction_class'],
    registry=registry
)

# Счётчик предсказаний по классам
PREDICTION_COUNT = Counter(
    'ml_service_predictions_total',
    'Total predictions by class',
    ['predicted_class', 'threshold'],
    registry=registry
)

# Событие обновления модели
MODEL_UPDATE_COUNT = Counter(
    'ml_service_model_updates_total',
    'Total number of model updates',
    ['status'],  # success, failure
    registry=registry
)

# Текущий run_id активной модели
CURRENT_MODEL_RUN_ID = Gauge(
    'ml_service_current_model_run_id_info',
    'Information about currently loaded model',
    ['run_id', 'model_type'],
    registry=registry
)

# Фичи, необходимые для текущей модели
MODEL_FEATURES = Gauge(
    'ml_service_model_features_count',
    'Number of features required by current model',
    registry=registry
)

def generate_metrics() -> bytes:
    from prometheus_client import generate_latest
    return generate_latest(registry)


def get_content_type() -> str:
    return CONTENT_TYPE_LATEST


class MetricsTimer:
    
    def __init__(self, histogram: Histogram, labels: Optional[dict] = None):
        self.histogram = histogram
        self.labels = labels or {}
        self.start_time: Optional[float] = None
        
    def __enter__(self):
        self.start_time = time.time()
        return self
        
    def __exit__(self, *args):
        duration = time.time() - self.start_time
        if self.labels:
            self.histogram.labels(**self.labels).observe(duration)
        else:
            self.histogram.observe(duration)


def observe_feature_value(feature_name: str, value: float): 
    if value is not None and isinstance(value, (int, float)):
        FEATURE_STATS.labels(feature_name=feature_name).observe(value)


def record_missing_value(feature_name: str):
    MISSING_VALUES_COUNT.labels(feature_name=feature_name).inc()


def record_prediction(probability: float, prediction: int, threshold: float = 0.5):
    pred_class = str(prediction)
    PREDICTION_PROBABILITY.labels(prediction_class=pred_class).observe(probability)
    PREDICTION_COUNT.labels(
        predicted_class=pred_class, 
        threshold=str(threshold)
    ).inc()


def record_model_update(success: bool):
    status = 'success' if success else 'failure'
    MODEL_UPDATE_COUNT.labels(status=status).inc()


def update_current_model_info(run_id: str, model_type: str = 'sklearn'):
    CURRENT_MODEL_RUN_ID.clear()
    CURRENT_MODEL_RUN_ID.labels(run_id=run_id, model_type=model_type).set(1)


def update_model_features_count(features_count: int):
    MODEL_FEATURES.set(features_count)