from typing import Any
from contextlib import asynccontextmanager
import time
import logging

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError
import mlflow.exceptions

from ml_service import config
from ml_service.features import to_dataframe
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)
from ml_service.metrics import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    PREDICT_LATENCY,
    PREPROCESS_LATENCY,
    MODEL_INFERENCE_LATENCY,
    PREDICTION_VALUE,
    PREDICTION_PROBABILITY,
    FEATURE_VALUE,
    MODEL_UPDATE_TOTAL,
    get_metrics_output,
    update_model_info,
)

logger = logging.getLogger(__name__)

MODEL = Model()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_mlflow()
    run_id = config.default_run_id()
    MODEL.set(run_id=run_id)
    update_model_info(MODEL)
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="MLflow FastAPI service", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        elapsed = time.time() - start
        endpoint = request.url.path
        status = str(response.status_code)
        REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=status).inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)
        return response

    @app.exception_handler(ValidationError)
    async def validation_exception_handler(request: Request, exc: ValidationError):
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.get("/health")
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        if model_state.model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return {"status": "ok", "run_id": model_state.run_id}

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model_state = MODEL.get()
        if model_state.model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded yet")

        preprocess_start = time.time()
        try:
            df = to_dataframe(request, needed_columns=MODEL.features)
        except Exception as e:
            logger.error("Preprocessing failed: %s", e)
            raise HTTPException(status_code=422, detail=f"Feature preprocessing error: {e}")
        preprocess_elapsed = time.time() - preprocess_start
        PREPROCESS_LATENCY.observe(preprocess_elapsed)

        for col in df.columns:
            val = df[col].iloc[0]
            try:
                FEATURE_VALUE.labels(feature=col).observe(float(val))
            except (TypeError, ValueError):
                pass

        missing = [f for f in MODEL.features if f not in df.columns or df[f].isnull().all()]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required features: {missing}",
            )

        inference_start = time.time()
        try:
            probability = float(model_state.model.predict_proba(df)[0][1])
        except Exception as e:
            logger.error("Model inference failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Model inference error: {e}")
        inference_elapsed = time.time() - inference_start
        MODEL_INFERENCE_LATENCY.observe(inference_elapsed)

        prediction = int(probability >= 0.5)

        PREDICTION_VALUE.labels(prediction=str(prediction)).inc()
        PREDICTION_PROBABILITY.observe(probability)

        total_elapsed = preprocess_elapsed + inference_elapsed
        PREDICT_LATENCY.observe(total_elapsed)

        return PredictResponse(prediction=prediction, probability=probability)

    @app.post("/updateModel", response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        if not run_id or not run_id.strip():
            raise HTTPException(status_code=422, detail="run_id cannot be empty")

        try:
            MODEL.set(run_id=run_id)
        except mlflow.exceptions.MlflowException as e:
            logger.error("MLflow error loading run %s: %s", run_id, e)
            raise HTTPException(
                status_code=404,
                detail=f"Model not found for run_id '{run_id}': {e}",
            )
        except Exception as e:
            logger.error("Unexpected error loading model for run %s: %s", run_id, e)
            raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

        MODEL_UPDATE_TOTAL.inc()
        update_model_info(MODEL)

        return UpdateModelResponse(run_id=run_id)

    @app.get("/metrics")
    def metrics():
        return Response(content=get_metrics_output(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()