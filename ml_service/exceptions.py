from fastapi.responses import JSONResponse


class InputContainsNan(Exception):
    """Raised when input/DataFrame contains NaN or None values (missing required features)."""


def input_contains_nan_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={'detail': 'Input contains missing values (NaN). All required features must be provided.'},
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
