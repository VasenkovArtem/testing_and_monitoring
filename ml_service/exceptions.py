from fastapi.responses import JSONResponse


class MissingRequiredFeatures(Exception):
    """Raised when input misses at least one model-required feature."""

    def __init__(self, missing_features: list[str]):
        self.missing_features = missing_features
        super().__init__('Missing required features')


def missing_required_features_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            'detail': 'Missing required features for model inference.',
            'missing_features': exc.missing_features,
        },
    )


class WrongRunId(Exception):
    """Raised when the run_id is not found in MLflow."""


def wrong_run_id_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={'detail': 'Run ID not found in MLflow.'},
    )


class ModelNotFound(Exception):
    """Raised when run exists but model artifact is missing for that run."""


def model_not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={'detail': 'Model artifact not found for this run.'},
    )
