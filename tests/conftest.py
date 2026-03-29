import sys
from unittest.mock import MagicMock

mlflow_mock = MagicMock()
mlflow_mock.sklearn = MagicMock()
mlflow_mock.pyfunc = MagicMock()
sys.modules["mlflow"] = mlflow_mock
sys.modules["mlflow.sklearn"] = mlflow_mock.sklearn
sys.modules["mlflow.pyfunc"] = mlflow_mock.pyfunc
