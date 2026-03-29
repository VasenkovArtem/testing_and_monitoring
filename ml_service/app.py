from typing import Any
from contextlib import asynccontextmanager
import logging
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from mlflow.exceptions import MlflowException

from ml_service import config
from ml_service.features import to_dataframe
from ml_service.mlflow_utils import configure_mlflow
from ml_service.model import Model, ModelLoadingError
from ml_service.schemas import (
    PredictRequest,
    PredictResponse,
    UpdateModelRequest,
    UpdateModelResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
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
        logger.info(f"Starting up with default run_id: {run_id}")
        MODEL.set(run_id=run_id)
        logger.info("Startup model loaded successfully")
    except Exception as e:
        logger.critical(f"Failed to load startup model: {e}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    # обработчик ошибок валидации pydantic
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning(f"Validation error: {exc.errors()}")
        return JSONResponse(
            status_code=400,
            content={"status": "error", "detail": "Invalid input data", "errors": exc.errors()}
        )

    # обработчик общих исключений
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "detail": "Internal server error"}
        )

    @app.get('/health')
    def health() -> dict[str, Any]:
        model_state = MODEL.get()
        run_id = model_state.run_id
        if model_state.model is None:
            return {'status': 'degraded', 'run_id': run_id, 'message': 'Model not loaded'}
        return {'status': 'ok', 'run_id': run_id}

    @app.post('/predict', response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model_state = MODEL.get()
        model = model_state.model
        
        if model is None:
            logger.error("Prediction requested but model is not loaded")
            raise HTTPException(status_code=503, detail='Model is not loaded yet')

        needed_features = MODEL.features
        if needed_features is None or len(needed_features) == 0:
            logger.error("Model features list is empty")
            raise HTTPException(status_code=500, detail='Model features metadata missing')

        try:
            df = to_dataframe(request, needed_columns=needed_features)
        except Exception as e:
            logger.error(f"Error converting request to dataframe: {e}", exc_info=True)
            raise HTTPException(status_code=400, detail='Failed to parse input data')

        """
        Проверка на отсутствующие значения (None) в требуемых колонках
        to_dataframe может пропустить None, но модель может не уметь их обрабатывать
        Если в схеме поля Optional, мы должны проверить их явно здесь
        """
        for col in needed_features:
            # есть ли в df этот столбец и есть ли там None
            if col in df.columns:
                if df[col].isnull().any():
                    logger.warning(f"Missing value for feature: {col}")
                    pass 
        
        """
        Более строгая проверка: если в запросе явно None для обязательного поля модели
        (Считаем все поля модели обязательными для надёжности)
        """
        for col in needed_features:
            val = getattr(request, col.replace('.', '_'), None)
            if val is None:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Missing required feature value: {col}"
                )

        try:
            probability = model.predict_proba(df)[0][1]
            prediction = int(probability >= 0.5)
        except Exception as e:
            logger.error(f"Model prediction failed: {e}", exc_info=True)
            raise HTTPException(status_code=400, detail=f'Prediction failed: {str(e)}')

        return PredictResponse(prediction=prediction, probability=float(probability))

    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        logger.info(f"Received request to update model to run_id: {run_id}")
        
        try:
            MODEL.set(run_id=run_id)
            logger.info(f"Model successfully updated to {run_id}")
            return UpdateModelResponse(run_id=run_id)
            
        except ModelLoadingError as e:
            logger.warning(f"Model update failed: {e}")
            error_msg = str(e).lower()
            
            if "resource_does_not_exist" in error_msg or "not found" in error_msg:
                raise HTTPException(
                    status_code=404, 
                    detail=f"Run ID '{run_id}' not found in MLflow"
                )
            raise HTTPException(status_code=400, detail=str(e))
            
        except Exception as e:
            logger.error(f"Unexpected error during model update: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail='Internal error during model update')

    return app


app = create_app()