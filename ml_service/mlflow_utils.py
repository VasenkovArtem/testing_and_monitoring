import mlflow

from ml_service import config


def configure_mlflow() -> None:
    uri = config.tracking_uri()
    if uri:
        mlflow.set_tracking_uri(uri)


def get_model_uri(run_id: str) -> str:
    return f'runs:/{run_id}/model'


def load_model(model_uri: str | None = None, run_id: str | None = None):
    if not model_uri:
        if not run_id:
            raise ValueError('run_id or model_uri is required')
        model_uri = get_model_uri(run_id)
    return mlflow.sklearn.load_model(model_uri)
