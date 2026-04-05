from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, ValidationError

from ml_service import config
from ml_service.drift import append_predict_row, start_drift_cron
from ml_service.features import NUMERIC_FEATURES, to_dataframe
from ml_service import metrics as prom_metrics
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model
from ml_service.schemas import PredictResponse, UpdateModelRequest, UpdateModelResponse


MODEL = Model()


class PredictPayload(BaseModel):
    features: dict[str, Any] | None = None
    model_config = ConfigDict(extra='allow')


def _feature_has(features: dict[str, Any], feature_name: str) -> bool:
    if feature_name in features:
        return True
    return feature_name.replace('.', '_') in features


def _extract_feature_mapping(payload: PredictPayload) -> dict[str, Any]:
    if payload.features is not None:
        if not isinstance(payload.features, dict):
            raise HTTPException(status_code=400, detail='`features` must be an object')
        return payload.features
    return dict(payload.model_extra or {})


def _http_exception_for_mlflow_load(exc: Exception) -> HTTPException:
    MlflowException: type[BaseException] | None = None
    try:
        from mlflow.exceptions import MlflowException as _MlflowException

        MlflowException = _MlflowException
    except ImportError:
        pass

    if MlflowException is not None and isinstance(exc, MlflowException):
        code = exc.get_http_status_code()
        if code == 404:
            return HTTPException(status_code=404, detail='Model run not found for provided run_id')
        if code == 400:
            return HTTPException(status_code=400, detail='Invalid MLflow run_id or model artifact')
        return HTTPException(status_code=500, detail='Failed to load model from MLflow')

    msg = str(exc).lower()
    if (
        '404' in msg
        or 'not found' in msg
        or 'does not exist' in msg
        or 'resource_does_not_exist' in msg
    ):
        return HTTPException(status_code=404, detail='Model run not found for provided run_id')
    return HTTPException(status_code=500, detail='Failed to load model from MLflow')


@asynccontextmanager
async def lifespan(app: FastAPI):
"""
Lifespan context manager for FastAPI application.
Loads the initial model from MLflow on startup.
"""
    configure_mlflow()
    run_id = config.default_run_id()
    MODEL.set(run_id=run_id)
    prom_metrics.set_active_model_info(run_id, MODEL.get().model)
    start_drift_cron()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    @app.get('/metrics')
    def metrics_endpoint() -> Response:
        body, media_type = prom_metrics.metrics_response_payload()
        return Response(content=body, media_type=media_type)

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = model_state.run_id
        return {'status': 'ok', 'run_id': run_id}

    @app.post('/predict', response_model=PredictResponse)
    async def predict(request: Request) -> PredictResponse:
        method, endpoint = 'POST', '/predict'
        wall_start = time.perf_counter()
        prom_metrics.http_requests_total.labels(method, endpoint).inc()
        try:
            try:
                payload_raw = await request.json()
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail='Invalid JSON body')
            except Exception as e:
                raise HTTPException(status_code=400, detail='Invalid request body') from e

            try:
                payload = PredictPayload.model_validate(payload_raw)
            except ValidationError as e:
                raise HTTPException(status_code=400, detail='Request payload validation failed') from e

            model_state = MODEL.get()
            model = model_state.model
            if model is None:
                raise HTTPException(status_code=503, detail='Model is not loaded yet')

            required_features = list(model.feature_names_in_)

            pre_start = time.perf_counter()
            try:
                feature_mapping = _extract_feature_mapping(payload)
                missing = [f for f in required_features if not _feature_has(feature_mapping, f)]
                if missing:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Missing required features for current model: {missing}",
                    )
                try:
                    df = to_dataframe(feature_mapping, needed_columns=required_features)
                except (KeyError, ValueError) as e:
                    raise HTTPException(status_code=400, detail='Invalid request: missing or unknown features') from e
                except TypeError as e:
                    raise HTTPException(status_code=400, detail='Invalid feature types') from e
            finally:
                pre_elapsed = time.perf_counter() - pre_start
                prom_metrics.ml_preprocess_duration_seconds.labels(endpoint).observe(pre_elapsed)

            for col in required_features:
                if col in NUMERIC_FEATURES:
                    prom_metrics.ml_numeric_feature_value.labels(col).observe(float(df.iloc[0][col]))

            try:
                inf_start = time.perf_counter()
                proba = model.predict_proba(df)[0]
                inf_elapsed = time.perf_counter() - inf_start
                prom_metrics.ml_inference_duration_seconds.labels(endpoint).observe(inf_elapsed)
                probability = float(proba[1]) if len(proba) > 1 else float(proba[0])
                prediction = int(probability >= 0.5)
            except Exception as e:
                raise HTTPException(status_code=500, detail='Model prediction failed') from e

            prom_metrics.ml_prediction_probability.labels(endpoint).observe(probability)
            prom_metrics.ml_predictions_total.labels(str(prediction)).inc()

            row_for_drift: dict[str, Any] = {
                c: float(df.iloc[0][c]) if c in NUMERIC_FEATURES else str(df.iloc[0][c])
                for c in required_features
            }
            append_predict_row(row_for_drift)

            return PredictResponse(prediction=prediction, probability=probability)
        except HTTPException as e:
            prom_metrics.http_errors_total.labels(method, endpoint, str(e.status_code)).inc()
            raise
        finally:
            wall_elapsed = time.perf_counter() - wall_start
            prom_metrics.http_request_duration_seconds.labels(method, endpoint).observe(wall_elapsed)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    async def update_model(request: Request) -> UpdateModelResponse:
        method, endpoint = 'POST', '/updateModel'
        wall_start = time.perf_counter()
        prom_metrics.http_requests_total.labels(method, endpoint).inc()
        try:
            try:
                payload_raw = await request.json()
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail='Invalid JSON body')
            except Exception as e:
                raise HTTPException(status_code=400, detail='Invalid request body') from e

            try:
                req = UpdateModelRequest.model_validate(payload_raw)
            except ValidationError as e:
                raise HTTPException(status_code=400, detail='Request payload validation failed') from e

            try:
                MODEL.set(run_id=req.run_id)
            except Exception as e:
                raise _http_exception_for_mlflow_load(e) from e

            prom_metrics.set_active_model_info(req.run_id, MODEL.get().model)

            return UpdateModelResponse(run_id=req.run_id)
        except HTTPException as e:
            prom_metrics.http_errors_total.labels(method, endpoint, str(e.status_code)).inc()
            raise
        finally:
            wall_elapsed = time.perf_counter() - wall_start
            prom_metrics.http_request_duration_seconds.labels(method, endpoint).observe(wall_elapsed)

    return app


app = create_app()
