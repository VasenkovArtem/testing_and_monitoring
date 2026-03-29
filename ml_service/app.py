from typing import Any
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException,Response
from ml_service import config
from ml_service.features import to_dataframe,validate_features
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)
from ml_service.metrics import (
    HTTP_REQUESTS,
    HTTP_REQUEST_DURATION,
    PREPROCESS_TIME,
    INFERENCE_TIME,
    TOTAL_PREDICT_TIME,
    PREDICT_PROB,
    PREDICT_CLASS,
    MODEL_UPDATED,
    FEATURE_VALUE,
    MODEL_TYPE,
    CURRENT_FEATURE_NAMES
)
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import time
import asyncio
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import RemoteWorkspace

def update_feature_names_metric(features_list):
    CURRENT_FEATURE_NAMES.clear()
    for feature in features_list:
        CURRENT_FEATURE_NAMES.labels(feature_name=feature).set(1)

MODEL = Model()

EVIDENTLY_URL = "http://158.160.2.37:8000/"
PROJECT_ID = "019d061f-cc08-7b5e-b932-d792a1f258e2"
drift_buffer = []
reference_df = None

def load_reference():
    try:
        df = pd.read_csv("reference.csv")
        print(f"Loaded reference data: {len(df)} rows")
        return df
    except Exception as e:
        print(f"Could not load reference.csv: {e}")
        return None

async def report_drift_periodically():
    while True:
        await asyncio.sleep(30)
        if not drift_buffer or reference_df is None:
            continue
        current = pd.DataFrame(drift_buffer.copy())
        drift_buffer.clear()
        report = Report(metrics=[DataDriftPreset()])
        result = report.run(reference_data=reference_df, current_data=current)
        workspace = RemoteWorkspace(EVIDENTLY_URL)
        workspace.add_run(PROJECT_ID, result)
        print(f"Drift report sent, {len(current)} rows")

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
        update_feature_names_metric(MODEL.features)
        global reference_df
        reference_df = load_reference()
        if reference_df is not None:
            asyncio.create_task(report_drift_periodically())
            print("Evidently drift monitoring started")
        else:
            print("Evidently disabled: no reference data")
    except Exception as e:
        print(f"Warning: Failed to load initial model: {e}")
    yield
    # add any teardown logic here if needed


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = model_state.run_id
        return {'status': 'ok', 'run_id': run_id}

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        start_total = time.time()
        method = "POST"
        endpoint = "/predict"

        model = MODEL.get().model
        if model is None:
            HTTP_REQUESTS.labels(method, endpoint, "503").inc()
            raise HTTPException(status_code=503, detail='Model is not loaded yet')
        try:
            start_preprocess = time.time()

            missing_features = validate_features(request, MODEL.features)
            if missing_features:
                HTTP_REQUESTS.labels(method, endpoint, "400").inc()
                raise HTTPException(
                    status_code=400,
                    detail=f'Missing required features: {missing_features}'
                )

            df = to_dataframe(request, needed_columns=MODEL.features)

            for col in df.columns:
                val = df[col].iloc[0]
                if isinstance(val, (int, float)):
                    FEATURE_VALUE.labels(feature_name=col).observe(float(val))

            PREPROCESS_TIME.observe(time.time() - start_preprocess)

            start_inference = time.time()

            probability = model.predict_proba(df)[0][1]
            prediction = int(probability >= 0.5)

            record = {col: getattr(request, col.replace('.', '_'), None) for col in MODEL.features}
            drift_buffer.append(record)

            INFERENCE_TIME.observe(time.time() - start_inference)

            PREDICT_PROB.observe(probability)
            PREDICT_CLASS.labels(**{"class": str(prediction)}).inc()

            HTTP_REQUESTS.labels(method, endpoint, "200").inc()

            return PredictResponse(prediction=prediction, probability=probability)

        finally:
            duration = time.time() - start_total

            TOTAL_PREDICT_TIME.observe(duration)

            HTTP_REQUEST_DURATION.labels(method, endpoint).observe(duration)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        method = "POST"
        endpoint = "/updateModel"

        try:
            MODEL.set(run_id=req.run_id)
            MODEL_UPDATED.inc()
            update_feature_names_metric(MODEL.features)
            model_instance = MODEL.get().model
            if hasattr(model_instance, 'steps') and model_instance.steps:
                final_estimator = model_instance.steps[-1][1]
                model_type_name = type(final_estimator).__name__
            else:
                model_type_name = type(model_instance).__name__
            MODEL_TYPE.clear()
            MODEL_TYPE.labels(type=model_type_name).set(1)

            HTTP_REQUESTS.labels(method, endpoint, "200").inc()
            return UpdateModelResponse(run_id=req.run_id)
        except Exception as e:
            HTTP_REQUESTS.labels(method, endpoint, "400").inc()
            raise HTTPException(
                status_code=400,
                detail=f'Failed to load model with run_id={req.run_id}: {str(e)}'
            )
    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
