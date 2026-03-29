# MLflow + FastAPI service

Сервис на FastAPI, который:
- при старте приложения загружает ML‑модель из MLflow
- имеет хэндлер `POST /predict` &mdash; принимает на вход признаки
- имеет хэндлер `POST /updateModel`, который принимает `run_id` и подменяет текущую модель на модель из этого run

## Переменные окружения

- **`MLFLOW_TRACKING_URI`**: URI вашего MLflow Tracking Server (например, `http://158.160.2.37:5000/`)
- **`DEFAULT_RUN_ID`**: то модель загрузится из запуска с этим ID
- **`EVIDENTLY_URL`**: URL Evidently UI/API (по умолчанию `http://158.160.2.37:8000/`)
- **`EVIDENTLY_PROJECT_ID`**: ID проекта в Evidently, куда отправлять drift run
- **`DRIFT_CHECK_INTERVAL_SECONDS`**: интервал запуска drift-проверки (по умолчанию `300`)
- **`DRIFT_REFERENCE_WINDOW_SIZE`**: размер reference окна в памяти (по умолчанию `200`)
- **`DRIFT_CURRENT_WINDOW_SIZE`**: размер current окна в памяти (по умолчанию `200`)
- **`DRIFT_MIN_DATASET_SIZE`**: минимальный размер обеих выборок для запуска отчёта (по умолчанию `50`)

## Запуск

Через docker compose:

```bash
export MLFLOW_TRACKING_URI=http://158.160.2.37:5000/
export DEFAULT_RUN_ID=<your_run_id>
docker compose up --build
```

Сервис будет доступен на `http://<ip>:8892`.

## Data Drift Monitoring (Evidently)

Сервис собирает входные данные из `POST /predict` в in-memory окна:
- сначала заполняет `reference` окно;
- затем копит `current` окно;
- по cron-подобной корутине строит `DataDriftPreset` отчёт и отправляет результат в Evidently.

Периодическая задача регистрируется при старте через `asyncio.ensure_future(...)`.

