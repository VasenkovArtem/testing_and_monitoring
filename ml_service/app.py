from typing import Any
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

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

MODEL = Model()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        configure_mlflow()
        run_id = config.default_run_id()
        MODEL.set(run_id=run_id)
    except Exception as e:
        print(f"Failed to load initial model: {e}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    @app.exception_handler(ValidationError)
    async def validation_exception_handler(request: Request, exc: ValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors(), "body": exc.body},
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error": str(exc)},
        )

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = getattr(model_state, "run_id", None)
        return {'status': 'ok', 'run_id': run_id}

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model_state = MODEL.get()
        model = getattr(model_state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail='Model is not loaded yet')

        try:
            df = to_dataframe(request, needed_columns=MODEL.features)
        except KeyError as e:
            raise HTTPException(
                status_code=400, detail=f'Missing feature(s): {e}'
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f'Invalid input: {e}')

        try:
            probability = model.predict_proba(df)[0][1]
            prediction = int(probability >= 0.5)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f'Model prediction failed: {e}')

        return PredictResponse(prediction=prediction, probability=probability)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        try:
            MODEL.set(run_id=run_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f'Invalid run_id: {run_id}')
        except Exception as e:
            raise HTTPException(status_code=500, detail=f'Failed to update model: {e}')

        return UpdateModelResponse(run_id=run_id)

    return app


app = create_app()
