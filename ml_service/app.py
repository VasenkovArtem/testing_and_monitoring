from typing import Any
import time
from contextlib import asynccontextmanager

import asyncio
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response, Request

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.ui.workspace import RemoteWorkspace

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

EVIDENTLY_URL = "http://158.160.2.37:8000/"
PROJECT_ID = "019d1a1f-5a18-7909-898e-0b2bdda32e1c"


REQUEST_COUNT = Counter("http_requests_total", "Total HTTP Requests", ["method", "endpoint", "http_status"])
REQUEST_LATENCY = Histogram("http_request_duration_seconds", "HTTP Request Latency", ["endpoint"])
MODEL_INFO = Gauge("model_info", "Current model info", ["model_type", "run_id"])
PREDICTION_PROBABILITY = Histogram("prediction_probability", "Distribution of model probabilities", buckets=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

FEATURE_AGE = Histogram("feature_age_distribution", "Age", buckets=[0, 18, 30, 45, 60, 100])
MODEL_PREDICTIONS = Counter("model_predictions_total", "Predictions", ["class_label"])

MODEL = Model()


data_buffer = []
data_lock = asyncio.Lock()
async def drift_monitoring_task():
    workspace = RemoteWorkspace(EVIDENTLY_URL)
    while True:
        await asyncio.sleep(60)
        async with data_lock:
            if len(data_buffer) < 20:
                continue
            df = pd.DataFrame(data_buffer)
            data_buffer.clear()
        midpoint = len(df) // 2
        ref, curr = df.iloc[:midpoint], df.iloc[midpoint:]
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=curr)
        try:
            workspace.add_report(PROJECT_ID, report)
        except:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI application.
    Loads the initial model from MLflow on startup.
    """
    configure_mlflow()
    monitor = asyncio.create_task(drift_monitoring_task())

    run_id = config.default_run_id()
    MODEL.set(run_id=run_id)
    MODEL_INFO.labels(model_type="initial", run_id=run_id).set(1)
    yield

    monitor.cancel()
    # add any teardown logic here if needed


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    @app.middleware("http")
    async def monitor_requests(request: Request, call_next):
        start = time.time()
        try:
            response = await call_next(request)
            status = str(response.status_code)
        except Exception as e:
            REQUEST_COUNT.labels(method=request.method, endpoint=request.url.path, http_status="500").inc()
            raise e from None
        REQUEST_COUNT.labels(method=request.method, endpoint=request.url.path, http_status=status).inc()
        REQUEST_LATENCY.labels(endpoint=request.url.path).observe(time.time() - start)
        return response

    @app.get('/metrics')
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get('/health')
    def health() -> dict[str, Any]:
        state = MODEL.get()
        return {'status': 'ok' if state.model else 'no_model', 'run_id': state.run_id}

    @app.post('/predict', response_model=PredictResponse)
    async def predict(request: PredictRequest) -> PredictResponse:
        data_dict = request.model_dump(by_alias=True)
        # raise RuntimeError()
        async with data_lock:
            data_buffer.append(data_dict)
        
        FEATURE_AGE.observe(request.age if request.age else 0)
        all_cat = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex', 'native.country']
        num_cols = [f for f in data_dict.keys() if f not in all_cat]
        cat_cols = [f for f in data_dict.keys() if f in all_cat]
        vals = [data_dict[f] for f in num_cols + cat_cols]
        arr = np.array(vals[:len(MODEL.features)]).reshape(1, -1)

        state = MODEL.get()
        if not state.model:
            raise HTTPException(status_code=503, detail="no model")
        try:
            prob = float(state.model.predict_proba(arr)[0][1])
            label = int(prob >= 0.5)
            MODEL_PREDICTIONS.labels(class_label=str(label)).inc()
            PREDICTION_PROBABILITY.observe(prob)
            return PredictResponse(prediction=label, probability=prob)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        try:
            MODEL.set(run_id=req.run_id)
            MODEL_INFO.clear()
            MODEL_INFO.labels(model_type="updated", run_id=req.run_id).set(1)
            return UpdateModelResponse(run_id=req.run_id)
        except Exception as e:
            raise HTTPException(status_code=404, detail=str(e))

    return app


app = create_app()
