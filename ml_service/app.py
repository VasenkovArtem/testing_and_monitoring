from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ml_service import config
from ml_service.evidently_monitor import DriftBuffer, evidently_report_loop
from ml_service.features import request_features_dict, to_dataframe
from ml_service.metrics import (
    INFERENCE_SECONDS,
    MODEL_INFO,
    MODEL_UPDATES_TOTAL,
    PREPROCESS_SECONDS,
    PROBABILITY,
    PREDICTIONS_TOTAL,
    record_feature_values,
    update_process_stats,
)
from ml_service.middleware import PrometheusMiddleware
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model, ModelData
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)
from ml_service.validation import ensure_required_features, validate_run_id

logger = logging.getLogger(__name__)

MODEL = Model()
DRIFT_BUFFER = DriftBuffer(max_samples=int(__import__('os').getenv('EVIDENTLY_BUFFER_SIZE', '2000')))


def _refresh_model_info(data: ModelData) -> None:
    m = data.model
    rid = data.run_id or ''
    if m is None:
        MODEL_INFO.info({'run_id': rid, 'model_type': 'none', 'feature_count': '0', 'features': ''})
        return
    est = getattr(m, '_final_estimator', m)
    type_name = type(est).__name__
    feats = []
    names = getattr(m, 'feature_names_in_', None)
    if names is not None:
        feats = [str(x) for x in list(names)]
    feat_str = ','.join(feats)[:900]
    MODEL_INFO.info(
        {
            'run_id': rid,
            'model_type': type_name,
            'feature_count': str(len(feats)),
            'features': feat_str,
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_mlflow()
    run_id = config.default_run_id()
    try:
        MODEL.set(run_id=run_id)
    except MlflowException as e:
        logger.exception('Initial model load failed')
        raise RuntimeError(f'Failed to load DEFAULT_RUN_ID model: {e}') from e
    except Exception as e:
        logger.exception('Initial model load failed')
        raise RuntimeError(f'Failed to load model: {e}') from e
    _refresh_model_info(MODEL.get())

    drift_task: asyncio.Task[None] | None = None
    try:
        drift_task = asyncio.create_task(evidently_report_loop(MODEL, DRIFT_BUFFER))
    except Exception:
        logger.exception('Could not start Evidently background task')

    yield

    if drift_task is not None:
        drift_task.cancel()
        try:
            await drift_task
        except asyncio.CancelledError:
            pass


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    app.add_middleware(PrometheusMiddleware)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={'detail': exc.errors()})

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        return {'status': 'ok', 'run_id': model_state.run_id}

    @app.get('/metrics', response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        update_process_stats()
        return PlainTextResponse(
            generate_latest().decode('utf-8'),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model, needed, _ = MODEL.inference_snapshot()
        if model is None:
            raise HTTPException(status_code=503, detail='Model is not loaded yet')

        if not needed:
            raise HTTPException(status_code=503, detail='Model features are not available')

        ensure_required_features(request, needed)

        with PREPROCESS_SECONDS.labels(endpoint='/predict').time():
            try:
                df = to_dataframe(request, needed_columns=needed)
            except Exception as e:
                logger.exception('Preprocessing failed')
                raise HTTPException(status_code=422, detail=f'Invalid input for preprocessing: {e!s}') from e

        row_dict = request_features_dict(request, needed)
        record_feature_values(needed, row_dict)

        try:
            with INFERENCE_SECONDS.labels(endpoint='/predict').time():
                proba_matrix = model.predict_proba(df)
                probability = float(proba_matrix[0][1])
        except Exception as e:
            logger.exception('Inference failed')
            raise HTTPException(status_code=500, detail=f'Inference failed: {e!s}') from e

        prediction = int(probability >= 0.5)
        PREDICTIONS_TOTAL.labels(class_label=str(prediction)).inc()
        PROBABILITY.labels(endpoint='/predict').observe(probability)

        DRIFT_BUFFER.add(row_dict, prediction=prediction, probability=probability)

        update_process_stats()
        return PredictResponse(prediction=prediction, probability=probability)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = validate_run_id(req.run_id)
        try:
            MODEL.set(run_id=run_id)
        except MlflowException as e:
            MODEL_UPDATES_TOTAL.labels(outcome='failure').inc()
            msg = str(e)
            if 'RESOURCE_DOES_NOT_EXIST' in msg or '404' in msg or 'not found' in msg.lower():
                raise HTTPException(
                    status_code=404,
                    detail={'error': 'run_not_found', 'run_id': run_id, 'message': msg},
                ) from e
            raise HTTPException(
                status_code=502,
                detail={'error': 'mlflow_error', 'message': msg},
            ) from e
        except HTTPException:
            raise
        except Exception as e:
            MODEL_UPDATES_TOTAL.labels(outcome='failure').inc()
            logger.exception('Model update failed')
            raise HTTPException(status_code=502, detail=f'Failed to load model: {e!s}') from e

        MODEL_UPDATES_TOTAL.labels(outcome='success').inc()
        _refresh_model_info(MODEL.get())
        update_process_stats()
        return UpdateModelResponse(run_id=run_id)

    return app


app = create_app()
