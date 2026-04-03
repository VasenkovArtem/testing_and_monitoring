import asyncio
import contextlib
import logging
import time
from typing import Any
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Response

from ml_service import config
from ml_service.drift_monitor import DriftMonitor, run_drift_job
from ml_service.features import get_missing_features, request_to_feature_dict, to_dataframe
from ml_service.metrics import (
    INFERENCE_LATENCY_SECONDS,
    MODEL_PREDICTION_TOTAL,
    MODEL_PROBABILITY,
    MODEL_UPDATES_TOTAL,
    PREPROCESS_LATENCY_SECONDS,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    RESPONSES_TOTAL,
    metrics_asgi_app,
    observe_feature_stats,
    set_model_metadata,
)
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model, ModelLoadError
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)


LOGGER = logging.getLogger(__name__)
MODEL = Model()
DRIFT_MONITOR = DriftMonitor(max_buffer_size=config.drift_buffer_max_size())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI application.

    Loads the initial model from MLflow on startup.
    """
    configure_mlflow()
    try:
        run_id = config.default_run_id()
        MODEL.set(run_id=run_id)
        state = MODEL.get()
        set_model_metadata(
            run_id=state.run_id,
            model_type=state.model_type,
            features=state.features,
        )
    except Exception as error:
        LOGGER.exception('Failed to load default model: %s', error)

    drift_task = asyncio.create_task(run_drift_job(DRIFT_MONITOR))
    try:
        yield
    finally:
        drift_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await drift_task


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)
    app.mount('/metrics', metrics_asgi_app())

    @app.middleware('http')
    async def collect_http_metrics(request: Request, call_next) -> Response:
        method = request.method
        path = request.url.path
        started_at = time.perf_counter()
        REQUESTS_TOTAL.labels(method=method, path=path).inc()

        try:
            response = await call_next(request)
        except Exception:
            elapsed = time.perf_counter() - started_at
            RESPONSES_TOTAL.labels(method=method, path=path, status_code='500').inc()
            REQUEST_LATENCY_SECONDS.labels(method=method, path=path).observe(elapsed)
            raise

        elapsed = time.perf_counter() - started_at
        RESPONSES_TOTAL.labels(
            method=method,
            path=path,
            status_code=str(response.status_code),
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(method=method, path=path).observe(elapsed)
        return response

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        return {
            'status': 'ok',
            'run_id': model_state.run_id,
            'model_type': model_state.model_type,
        }

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        state = MODEL.get()
        model = state.model
        if model is None:
            raise HTTPException(status_code=503, detail='Model is not loaded yet')

        features = list(state.features)
        missing_features = get_missing_features(req=request, needed_columns=features)
        if missing_features:
            raise HTTPException(
                status_code=422,
                detail={
                    'message': 'Missing required model features',
                    'missing_features': missing_features,
                },
            )

        payload = request_to_feature_dict(request)
        preprocess_started_at = time.perf_counter()
        df = to_dataframe(request, needed_columns=features)
        PREPROCESS_LATENCY_SECONDS.observe(time.perf_counter() - preprocess_started_at)
        observe_feature_stats(payload=payload, required_features=features)

        inference_started_at = time.perf_counter()
        try:
            probability = float(model.predict_proba(df)[0][1])
        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f'Model inference failed: {error}',
            ) from error
        INFERENCE_LATENCY_SECONDS.observe(time.perf_counter() - inference_started_at)
        prediction = int(probability >= 0.5)
        MODEL_PROBABILITY.observe(probability)
        MODEL_PREDICTION_TOTAL.labels(prediction=str(prediction)).inc()

        drift_row = {feature: payload.get(feature) for feature in features}
        drift_row['prediction'] = prediction
        drift_row['probability'] = probability
        DRIFT_MONITOR.add_record(drift_row)

        return PredictResponse(prediction=prediction, probability=probability)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id.strip()
        try:
            MODEL.set(run_id=run_id)
        except ModelLoadError as error:
            MODEL_UPDATES_TOTAL.labels(status='failure').inc()
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            MODEL_UPDATES_TOTAL.labels(status='failure').inc()
            raise HTTPException(
                status_code=502,
                detail=f'Failed to update model: {error}',
            ) from error

        state = MODEL.get()
        set_model_metadata(
            run_id=state.run_id,
            model_type=state.model_type,
            features=state.features,
        )
        MODEL_UPDATES_TOTAL.labels(status='success').inc()
        return UpdateModelResponse(run_id=run_id)

    return app


app = create_app()
