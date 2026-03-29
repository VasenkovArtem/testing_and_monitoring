import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from ml_service import config
from ml_service.drift import drift_monitor
from ml_service.features import to_dataframe
from ml_service.metrics import (
    ERROR_COUNT,
    FEATURE_VALUES,
    INFERENCE_TIME,
    MODEL_INFO,
    MODEL_UPDATE_COUNTER,
    PREDICTION_PROBABILITY,
    PREDICTION_VALUE,
    PREPROCESSING_TIME,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    track_resources,
)
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)

logger = logging.getLogger(__name__)

MODEL = Model()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_mlflow()
    run_id = config.default_run_id()
    try:
        MODEL.set(run_id=run_id)
        _update_model_info_metric(run_id)
    except Exception as e:
        logger.error(f"Failed to load default model: {e}")
    drift_monitor.start()
    yield
    drift_monitor.stop()


def _update_model_info_metric(run_id: str) -> None:
    model_state = MODEL.get()
    model = model_state.model
    model_type = "unknown"
    features_str = "unknown"
    if model is not None:
        try:
            if hasattr(model, "named_steps"):
                last_step_name = list(model.named_steps.keys())[-1]
                model_type = type(model.named_steps[last_step_name]).__name__
            else:
                model_type = type(model).__name__
        except Exception:
            pass
        try:
            features_str = ",".join(model.feature_names_in_.tolist())
        except Exception:
            pass
    MODEL_INFO.labels(run_id=run_id, model_type=model_type, features=features_str).set(
        1
    )


def create_app() -> FastAPI:
    app = FastAPI(title="MLflow FastAPI service", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start

        endpoint = request.url.path
        method = request.method
        status = str(response.status_code)

        REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=status).inc()
        REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(duration)

        if response.status_code >= 500:
            ERROR_COUNT.labels(method=method, endpoint=endpoint, error_type="5xx").inc()
        elif response.status_code >= 400:
            ERROR_COUNT.labels(method=method, endpoint=endpoint, error_type="4xx").inc()

        track_resources()
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = model_state.run_id
        return {"status": "ok", "run_id": run_id}

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model_state = MODEL.get()
        model = model_state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded yet")

        try:
            needed = MODEL.features.tolist()
        except Exception:
            needed = list(MODEL.features)

        missing = []
        for col in needed:
            attr_name = col.replace(".", "_")
            val = getattr(request, attr_name, None)
            if val is None:
                missing.append(col)
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required features for current model: {missing}",
            )

        try:
            preprocess_start = time.perf_counter()
            df = to_dataframe(request, needed_columns=needed)
            preprocess_duration = time.perf_counter() - preprocess_start
            PREPROCESSING_TIME.observe(preprocess_duration)
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            raise HTTPException(
                status_code=400, detail=f"Data preprocessing failed: {e}"
            )

        for col in df.columns:
            try:
                val = df[col].iloc[0]
                if isinstance(val, (int, float, np.integer, np.floating)):
                    FEATURE_VALUES.labels(feature=col).observe(float(val))
            except Exception:
                pass

        try:
            inference_start = time.perf_counter()
            probability = float(model.predict_proba(df)[0][1])
            inference_duration = time.perf_counter() - inference_start
            INFERENCE_TIME.observe(inference_duration)
        except Exception as e:
            logger.error(f"Inference error: {e}")
            raise HTTPException(status_code=500, detail=f"Model inference failed: {e}")

        prediction = int(probability >= 0.5)

        PREDICTION_VALUE.labels(prediction=str(prediction)).inc()
        PREDICTION_PROBABILITY.observe(probability)

        drift_monitor.collect(df, prediction, probability)

        return PredictResponse(prediction=prediction, probability=probability)

    @app.post("/updateModel", response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        if not run_id or not run_id.strip():
            raise HTTPException(
                status_code=400, detail="run_id must be a non-empty string"
            )

        try:
            MODEL.set(run_id=run_id)
        except Exception as e:
            logger.error(f"Failed to load model for run_id={run_id}: {e}")
            raise HTTPException(
                status_code=400,
                detail=f"Failed to load model for run_id '{run_id}': {e}",
            )

        MODEL_UPDATE_COUNTER.inc()
        _update_model_info_metric(run_id)

        return UpdateModelResponse(run_id=run_id)

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app


app = create_app()
