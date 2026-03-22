# Project Structure

FastAPI ML service with MLflow model loading. This document describes the layout, conventions, and recommended patterns for development and testing.

---

## Directory Layout

```
testing_and_monitoring/
├── main.py                 # Uvicorn entrypoint → ml_service.app
├── docker-compose.yaml     # Local run + port mapping 1488→8890
├── Dockerfile              # Python 3.12-slim image
├── requirements.txt        # Dependencies
├── README.md               # Usage & env vars
├── project_structure.md    # This file
│
└── ml_service/             # Main application package
    ├── __init__.py
    ├── app.py              # FastAPI app, lifespan, routes
    ├── config.py           # Env: MLFLOW_TRACKING_URI, DEFAULT_RUN_ID
    ├── features.py         # FEATURE_COLUMNS, to_dataframe()
    ├── model.py            # Model container (thread-safe)
    ├── schemas.py          # Pydantic request/response models
    └── mlflow_utils.py     # MLflow setup, load_model()
```

---

## Recommended Test Structure

```
testing_and_monitoring/
├── tests/
│   ├── __init__.py
│   ├── conftest.py         # Pytest fixtures (app, client, model mocks)
│   │
│   ├── unit/
│   │   ├── __init__.py
│   │   ├── test_features.py      # to_dataframe()
│   │   ├── test_schemas.py      # Pydantic validation
│   │   └── test_mlflow_utils.py # get_model_uri(), load_model (mocked)
│   │
│   ├── integration/
│   │   ├── __init__.py
│   │   ├── test_app.py          # /health, /predict, /updateModel
│   │   └── test_model.py       # Model.get/set with mocked loader
│   │
│   └── e2e/                     # Optional: real MLflow + real model
│       └── __init__.py
│
└── ml_service/
    └── ...
```

---

## Module Responsibilities

| Module | Purpose | Dependencies |
|--------|---------|--------------|
| `main.py` | Thin entrypoint, imports `app` | `ml_service.app` |
| `app.py` | FastAPI app, lifespan, routes | config, features, model, schemas, mlflow_utils |
| `config.py` | Reads env vars for MLflow | `os` |
| `features.py` | Maps `PredictRequest` → DataFrame | pandas, schemas |
| `model.py` | Thread-safe model holder | mlflow_utils |
| `schemas.py` | Pydantic models | pydantic |
| `mlflow_utils.py` | MLflow setup + model load | mlflow, config |

---

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Status + `run_id` |
| POST | `/predict` | Predict from features → `prediction`, `probability` |
| POST | `/updateModel` | Swap model by `run_id` |

---

## Testing Conventions

### Unit tests

- **No MLflow/network** — mock `load_model`, `configure_mlflow`, `config.tracking_uri` / `default_run_id`.
- **Pure logic** — `to_dataframe()`, schema validation, `get_model_uri()`.
- **No app** — test modules in isolation.

### Integration tests

- Use `TestClient` from `httpx` / `starlette.testclient`.
- Override lifespan or use a test app with mocked model loading.
- Exercise `/health`, `/predict`, `/updateModel` with fake model and fixtures.

### Fixtures (`conftest.py`)

- `app` — FastAPI app with test lifespan (no real MLflow).
- `client` — `TestClient(app)`.
- `mock_model` — sklearn Pipeline mock with `predict_proba` and `feature_names_in_`.
- `sample_predict_request` — valid `PredictRequest` dict/body.

### Optional dev dependencies

```text
# Add to requirements-dev.txt or requirements
pytest>=8.0
pytest-asyncio>=0.24
httpx>=0.27
```

---

## Key Patterns

1. **Lifespan** — Model is loaded in `lifespan()`; for tests, replace with a function that sets a mock model.
2. **Global `MODEL`** — Tests can patch `ml_service.app.MODEL` or use a custom app with a test model instance.
3. **Feature columns** — `features.FEATURE_COLUMNS` must match `PredictRequest` fields (via `alias` where names differ).
4. **Config** — `config.tracking_uri()` and `config.default_run_id()` require env vars; patch or set them in tests.

---

## Quick Start for New Tests

1. Create `tests/` and `tests/conftest.py`.
2. Add `pytest`, `pytest-asyncio`, `httpx` if not present.
3. Write `tests/unit/test_features.py` for `to_dataframe()`.
4. Write `tests/integration/test_app.py` using `TestClient` and mocked model.
5. Run: `pytest tests/ -v`

---

## File Naming

- Tests: `test_<module>.py` mirroring `ml_service/<module>.py`.
- Fixtures: centralize in `conftest.py`, scope per directory as needed.
- Config: `pyproject.toml` or `pytest.ini` for pytest options (e.g. `asyncio_mode = auto`).
