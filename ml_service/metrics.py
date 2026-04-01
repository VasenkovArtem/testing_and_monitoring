from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Info,
    generate_latest,
    CONTENT_TYPE_LATEST,
    REGISTRY,
)

LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=LATENCY_BUCKETS,
)

PREDICT_LATENCY = Histogram(
    "predict_total_duration_seconds",
    "Total predict handler duration (preprocess + inference)",
    buckets=LATENCY_BUCKETS,
)

PREPROCESS_LATENCY = Histogram(
    "predict_preprocess_duration_seconds",
    "Feature preprocessing duration",
    buckets=LATENCY_BUCKETS,
)

MODEL_INFERENCE_LATENCY = Histogram(
    "model_inference_duration_seconds",
    "Model inference duration",
    buckets=LATENCY_BUCKETS,
)

PREDICTION_VALUE = Counter(
    "model_prediction_total",
    "Count of predictions by class",
    ["prediction"],
)

PREDICTION_PROBABILITY = Histogram(
    "model_prediction_probability",
    "Distribution of predicted probabilities",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

FEATURE_VALUE = Histogram(
    "feature_value",
    "Distribution of numeric feature values",
    ["feature"],
    buckets=(1, 5, 10, 18, 25, 35, 45, 55, 65, 75, 100, 500, 1000, 5000, 10000, 100000, 500000, 1000000),
)

MODEL_UPDATE_TOTAL = Counter(
    "model_update_total",
    "Total number of model updates via /updateModel",
)

MODEL_RUN_ID = Gauge(
    "model_current_run_id_info",
    "Current model run_id (always 1, use label)",
    ["run_id"],
)

MODEL_TYPE = Gauge(
    "model_current_type_info",
    "Current model type (always 1, use label)",
    ["model_type"],
)

MODEL_FEATURES = Gauge(
    "model_current_features_info",
    "Features required by current model (always 1, use label)",
    ["feature"],
)


def get_metrics_output() -> bytes:
    return generate_latest(REGISTRY)


def update_model_info(model_container) -> None:
    state = model_container.get()
    if state.model is None:
        return

    for sample in list(MODEL_RUN_ID._metrics.keys()):
        MODEL_RUN_ID.remove(*sample)
    MODEL_RUN_ID.labels(run_id=state.run_id or "unknown").set(1)

    pipeline = state.model
    if hasattr(pipeline, "steps"):
        final_estimator = pipeline.steps[-1][1]
        model_type = type(final_estimator).__name__
    else:
        model_type = type(pipeline).__name__

    for sample in list(MODEL_TYPE._metrics.keys()):
        MODEL_TYPE.remove(*sample)
    MODEL_TYPE.labels(model_type=model_type).set(1)

    try:
        features = list(model_container.features)
    except Exception:
        features = []

    for sample in list(MODEL_FEATURES._metrics.keys()):
        MODEL_FEATURES.remove(*sample)
    for feat in features:
        MODEL_FEATURES.labels(feature=feat).set(1)