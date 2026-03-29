from prometheus_client import Counter, Histogram, Gauge

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "http_status"]
)

HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
)

PREPROCESS_TIME = Histogram(
    "predict_preprocessing_seconds",
    "Time spent on preprocessing input data"
)

FEATURE_VALUE = Histogram(
    "feature_value",
    "Distribution of feature values",
    ["feature_name"]
)

INFERENCE_TIME = Histogram(
    "predict_inference_seconds",
    "Time spent on model inference"
)

TOTAL_PREDICT_TIME = Histogram(
    "predict_total_seconds",
    "Total time spent handling /predict request"
)

PREDICT_PROB = Histogram(
    "predict_probability",
    "Predicted probability"
)

PREDICT_CLASS = Counter(
    "predict_class_total",
    "Count of predicted classes",
    ["class"]
)

MODEL_UPDATED = Counter(
    "model_updated_total",
    "Number of times the model was updated"
)

MODEL_TYPE = Gauge(
    "model_type",
    "Type of model in production",
    ["type"]
)
CURRENT_FEATURE_NAMES = Gauge(
    "current_model_feature_names",
    "List of features used by current model",
    ["feature_name"]
)