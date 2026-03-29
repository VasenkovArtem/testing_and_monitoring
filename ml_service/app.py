import asyncio
from typing import Any
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ml_service import config
from ml_service.exceptions import (
    MissingRequiredFeatures,
    ModelNotFound,
    WrongRunId,
    missing_required_features_handler,
    model_not_found_handler,
    wrong_run_id_handler,
)
from ml_service.features import to_dataframe
from ml_service.mlflow_utils import configure_mlflow
from ml_service.metrics import (
    INFERENCE_DURATION_SECONDS,
    MODEL_PREDICTION_TOTAL,
    MODEL_PROBABILITY,
    MODEL_UPDATE_TOTAL,
    PREPROCESS_DURATION_SECONDS,
    mark_missing_features,
    now,
    observe_feature_values,
    set_prod_model_metadata,
    track_request_duration,
    update_system_metrics,
)
from ml_service.drift import (
    EvidentlyDriftMonitor,
    InMemoryDriftStore,
    run_drift_monitor_loop,
)
from ml_service.model import Model
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)


MODEL = Model()
DRIFT_STORE = InMemoryDriftStore(
    reference_window_size=config.drift_reference_window_size(),
    current_window_size=config.drift_current_window_size(),
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI application.

    Loads the initial model from MLflow on startup.
    """
    configure_mlflow()
    try:
        run_id = config.default_run_id()
    except RuntimeError:
        MODEL_UPDATE_TOTAL.labels(source='startup', status='skipped').inc()
        logger.warning('DEFAULT_RUN_ID is not set, service started without preloaded model')
        yield
        return

    try:
        MODEL.set(run_id=run_id)
        model_state = MODEL.get()
        set_prod_model_metadata(
            run_id=run_id,
            model=model_state.model,
            features=model_state.model.feature_names_in_,
        )
        DRIFT_STORE.reset()
        MODEL_UPDATE_TOTAL.labels(source='startup', status='success').inc()
    except Exception:
        MODEL_UPDATE_TOTAL.labels(source='startup', status='failure').inc()
        raise
    drift_task: asyncio.Task | None = None
    drift_stop_event = asyncio.Event()
    project_id = config.evidently_project_id()
    if project_id:
        monitor = EvidentlyDriftMonitor(
            store=DRIFT_STORE,
            evidently_url=config.evidently_url(),
            project_id=project_id,
            min_dataset_size=config.drift_min_dataset_size(),
        )
        drift_task = asyncio.ensure_future(
            run_drift_monitor_loop(
                monitor=monitor,
                interval_seconds=config.drift_check_interval_seconds(),
                stop_event=drift_stop_event,
            ),
        )
        logger.info('Started drift monitor task')
    else:
        logger.info('Drift monitor is disabled (EVIDENTLY_PROJECT_ID is not set)')

    yield

    if drift_task:
        drift_stop_event.set()
        await drift_task
    # add any teardown logic here if needed


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    app.add_exception_handler(MissingRequiredFeatures, missing_required_features_handler)
    app.add_exception_handler(WrongRunId, wrong_run_id_handler)
    app.add_exception_handler(ModelNotFound, model_not_found_handler)

    @app.middleware('http')
    async def metrics_middleware(request: Request, call_next):
        path = request.url.path
        started_at = now()
        response = await call_next(request)
        duration_s = now() - started_at
        if path != '/metrics':
            track_request_duration(
                method=request.method,
                path=path,
                status_code=response.status_code,
                duration_s=duration_s,
            )
        update_system_metrics()
        return response

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = model_state.run_id
        return {'status': 'ok', 'run_id': run_id}

    @app.get('/metrics', include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model = MODEL.get().model
        if model is None:
            raise HTTPException(status_code=503, detail='Model is not loaded yet')

        preprocess_started = now()
        needed_columns = list(MODEL.features)
        df = to_dataframe(request, needed_columns=needed_columns)
        PREPROCESS_DURATION_SECONDS.observe(now() - preprocess_started)

        missing_features = [column for column in needed_columns if df[column].isna().any()]
        if missing_features:
            mark_missing_features(missing_features)
            raise MissingRequiredFeatures(missing_features=missing_features)
        observe_feature_values(df)
        DRIFT_STORE.add_observation(df)

        inference_started = now()
        probability = model.predict_proba(df)[0][1]
        INFERENCE_DURATION_SECONDS.observe(now() - inference_started)
        prediction = int(probability >= 0.5)
        MODEL_PROBABILITY.observe(probability)
        MODEL_PREDICTION_TOTAL.labels(prediction=str(prediction)).inc()

        return PredictResponse(prediction=prediction, probability=probability)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        try:
            MODEL.set(run_id=run_id)
            model_state = MODEL.get()
            set_prod_model_metadata(
                run_id=run_id,
                model=model_state.model,
                features=model_state.model.feature_names_in_,
            )
            DRIFT_STORE.reset()
            MODEL_UPDATE_TOTAL.labels(source='api', status='success').inc()
        except Exception:
            MODEL_UPDATE_TOTAL.labels(source='api', status='failure').inc()
            raise
        return UpdateModelResponse(run_id=run_id)

    return app


app = create_app()
