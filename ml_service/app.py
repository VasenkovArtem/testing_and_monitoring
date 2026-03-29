from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response
from ml_service import config
from ml_service.exceptions import MissingFeaturesError, ModelLoadError
from ml_service.features import to_dataframe, validate_features_for_predict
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
    """
    Lifespan context manager for FastAPI application.

    Loads the initial model from MLflow on startup.
    """
    try:
        configure_mlflow()
        run_id = config.default_run_id()
        MODEL.set(run_id=run_id)
    except Exception as e:
        logger.warning('Startup model load failed: %s', e, exc_info=True)
    yield
    # add any teardown logic here if needed


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)
    @app.exception_handler(MissingFeaturesError)
    async def missing_features_handler(request: Request, exc: MissingFeaturesError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                'detail': 'Missing required features for prediction',
                'missing_features': exc.feature_names,
            },
        )
    @app.get('/health')
    def health() -> dict[str, Any]:
        state = MODEL.get()
        if state.model is None:
            return {
                'status': 'degraded',
                'run_id': state.run_id,
                'detail': 'Model is not loaded',
            }
        return {'status': 'ok', 'run_id': state.run_id}
    @app.get('/metrics')
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        state = MODEL.get()
        if state.model is None:
            raise HTTPException(status_code=503, detail='Model is not loaded yet')
        try:
            feature_names = MODEL.features
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        validate_features_for_predict(request, feature_names)
        df = to_dataframe(request, needed_columns=feature_names)
        try:
            proba = state.model.predict_proba(df)[0][1]
        except Exception as e:
            logger.exception('Inference failed')
            raise HTTPException(status_code=500, detail='Inference failed') from e
        prediction = int(proba >= 0.5)
        return PredictResponse(prediction=prediction, probability=float(proba))
    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        try:
            MODEL.set(run_id=req.run_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except ModelLoadError as e:
            raise HTTPException(status_code=400, detail=e.message) from e
        return UpdateModelResponse(run_id=req.run_id)
    return app


app = create_app()
