from typing import Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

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
    """
    Lifespan context manager for FastAPI application.

    Loads the initial model from MLflow on startup.
    """
    configure_mlflow()
    run_id = config.default_run_id()
    MODEL.set(run_id=run_id)
    yield
    # add any teardown logic here if needed


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    app.add_exception_handler(MissingRequiredFeatures, missing_required_features_handler)
    app.add_exception_handler(WrongRunId, wrong_run_id_handler)
    app.add_exception_handler(ModelNotFound, model_not_found_handler)

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = model_state.run_id
        return {'status': 'ok', 'run_id': run_id}

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model = MODEL.get().model
        if model is None:
            raise HTTPException(status_code=503, detail='Model is not loaded yet')

        needed_columns = list(MODEL.features)
        df = to_dataframe(request, needed_columns=needed_columns)
        missing_features = [column for column in needed_columns if df[column].isna().any()]
        if missing_features:
            raise MissingRequiredFeatures(missing_features=missing_features)

        probability = model.predict_proba(df)[0][1]
        prediction = int(probability >= 0.5)

        return PredictResponse(prediction=prediction, probability=probability)

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        MODEL.set(run_id=run_id)
        return UpdateModelResponse(run_id=run_id)

    return app


app = create_app()
