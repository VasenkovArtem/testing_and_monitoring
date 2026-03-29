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
from ml_service.metrics import ERROR_COUNT, record_missing_value


from fastapi.responses import Response
import pandas as pd 
import time
import psutil 
import os
from prometheus_client import make_asgi_app

from ml_service.metrics import (
    registry,
    REQUEST_COUNT,
    REQUEST_DURATION,
    ERROR_COUNT,
    MEMORY_USAGE,
    CPU_USAGE,
    PREPROCESSING_DURATION,
    INFERENCE_DURATION,
    observe_feature_value,
    record_missing_value,
    record_prediction,
    record_model_update,
    update_current_model_info,
    update_model_features_count,
    MetricsTimer,
    generate_metrics,
    get_content_type,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

MODEL = Model()


def _update_model_metrics():
    model_state = MODEL.get()
    if model_state.model is not None and model_state.run_id:
        features = MODEL.features
        update_current_model_info(run_id=model_state.run_id)
        update_model_features_count(len(features) if features else 0)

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
        
        _update_model_metrics()
        
    except Exception as e:
        logger.critical(f"Failed to load startup model: {e}")
    
    async def update_resource_metrics():
        import asyncio
        while True:
            try:
                process = psutil.Process(os.getpid())
                MEMORY_USAGE.set(process.memory_info().rss)
                CPU_USAGE.set(process.cpu_percent(interval=1))
            except Exception as e:
                logger.warning(f"Failed to update resource metrics: {e}")
            await asyncio.sleep(30)
    
    import asyncio
    resource_task = asyncio.create_task(update_resource_metrics())
    
    yield
    
    resource_task.cancel()


def create_app() -> FastAPI:
    app = FastAPI(title='MLflow FastAPI service', version='1.0.0', lifespan=lifespan)

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        """Middleware to track request metrics."""
        start_time = time.time()
        endpoint = request.url.path
        method = request.method
        
        try:
            response = await call_next(request)
            status = f"{response.status_code // 100}xx"
            REQUEST_COUNT.labels(
                endpoint=endpoint,
                method=method,
                status=status
            ).inc()
            return response
        except HTTPException as e:
            status = f"{e.status_code // 100}xx"
            REQUEST_COUNT.labels(
                endpoint=endpoint,
                method=method,
                status=status
            ).inc()
            ERROR_COUNT.labels(
                error_type='http_exception',
                endpoint=endpoint
            ).inc()
            raise
        except Exception as e:
            REQUEST_COUNT.labels(
                endpoint=endpoint,
                method=method,
                status='5xx'
            ).inc()
            ERROR_COUNT.labels(
                error_type='internal_error',
                endpoint=endpoint
            ).inc()
            raise
        finally:
            duration = time.time() - start_time
            REQUEST_DURATION.labels(
                endpoint=endpoint,
                method=method
            ).observe(duration)

    # обработчик ошибок валидации pydantic
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning(f"Validation error: {exc.errors()}")
        ERROR_COUNT.labels(error_type='validation_error', endpoint=request.url.path).inc()
        return JSONResponse(
            status_code=400,
            content={"status": "error", "detail": "Invalid input data", "errors": exc.errors()}
        )

    # обработчик общих исключений
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        ERROR_COUNT.labels(error_type='unhandled', endpoint=request.url.path).inc()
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

        preprocessing_start = time.time()
        try:
            df = to_dataframe(request, needed_columns=needed_features)
            
            for col in needed_features:
                if col in df.columns:
                    val = df[col].iloc[0]
                    if pd.isna(val):
                        record_missing_value(col)
                    elif isinstance(val, (int, float)):
                        observe_feature_value(col, float(val))
            
            for col in needed_features:
                val = getattr(request, col.replace('.', '_'), None)
                if val is None:
                    raise HTTPException(status_code=400, detail=f"Missing required feature: {col}")
                    
        finally:
            PREPROCESSING_DURATION.observe(time.time() - preprocessing_start)

        inference_start = time.time()
        try:
            probability = model.predict_proba(df)[0][1]
            prediction = int(probability >= 0.5)
        except Exception as e:
            logger.error(f"Model prediction failed: {e}", exc_info=True)
            raise HTTPException(status_code=400, detail=f'Prediction failed: {str(e)}')
        finally:
            INFERENCE_DURATION.observe(time.time() - inference_start)

        record_prediction(probability=float(probability), prediction=prediction)

        return PredictResponse(prediction=prediction, probability=float(probability))


    @app.post('/updateModel', response_model=UpdateModelResponse)
    def update_model(req: UpdateModelRequest) -> UpdateModelResponse:
        run_id = req.run_id
        logger.info(f"Received request to update model to run_id: {run_id}")
        
        try:
            MODEL.set(run_id=run_id)
            logger.info(f"Model successfully updated to {run_id}")
            
            record_model_update(success=True)
            _update_model_metrics() 
            
            return UpdateModelResponse(run_id=run_id)
            
        except ModelLoadingError as e:
            logger.warning(f"Model update failed: {e}")
            
            record_model_update(success=False)
            
            error_msg = str(e).lower()
            
            if "resource_does_not_exist" in error_msg or "not found" in error_msg:
                raise HTTPException(
                    status_code=404, 
                    detail=f"Run ID '{run_id}' not found in MLflow"
                )
            raise HTTPException(status_code=400, detail=str(e))
            
        except Exception as e:
            logger.error(f"Unexpected error during model update: {e}", exc_info=True)
            record_model_update(success=False)
            raise HTTPException(status_code=500, detail='Internal error during model update')
    
    @app.get('/metrics')
    async def metrics_endpoint():
        """Endpoint for Prometheus to scrape metrics."""
        return Response(
            content=generate_metrics(),
            media_type=get_content_type()
        )

    return app


app = create_app()