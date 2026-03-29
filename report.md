# Обработка ошибок

## Реализованные проверки

0. **Невалидный вход (pydantic)**  
   Автоматически обрабатывается FastAPI/Pydantic → 422 при неверных типах, некорректном JSON.

1. **Не переданы фичи для модели**  
   Проверка: собираем `missing_features` среди `needed_columns` в `/predict`  
   Исключение: `MissingRequiredFeatures` → 422  
   Сообщение: "Missing required features for model inference."

2. **Невалидный run_id**  
   Проверка: `mlflow.get_run(run_id)` в `get_model_uri()`  
   Исключение: `WrongRunId` при `MlflowException` с `error_code == RESOURCE_DOES_NOT_EXIST` → 404  
   Сообщение: "Run ID not found in MLflow."

3. **Модель не найдена для run**  
   Проверка: `MlflowClient().list_artifacts(run_id)` → проверяем наличие `path == 'model'`  
   Исключение: `ModelNotFound` → 404  
   Сообщение: "Model artifact not found for this run."

## Реализация

- Кастомные исключения и handlers в `ml_service/exceptions.py`
- Проверки в `mlflow_utils.get_model_uri()` и `app.predict()`
- Регистрация handlers через `app.add_exception_handler()`

## Добавленные тесты (кратко)

- `tests/unit/test_features.py` — проверка предобработки: 
    `to_dataframe`, 
    aliases, 
    `needed_columns`, 
    пропуски.
- `tests/unit/test_mlflow_utils.py` — проверка загрузки модели:
    успешный `load_model`, `WrongRunId`, `ModelNotFound`.
- `tests/unit/test_schemas.py` — валидация запросов/ответов Pydantic (валидные и невалидные кейсы).
- `tests/integration/test_app.py` — проверка хэндлеров и API:
    `/health`,
    `/predict`,
    `/updateModel`,
    статусы 200/422/404.
- `tests/integration/test_model.py` — проверка контейнера модели (`Model.set/get/features`) с mock загрузки.
- `tests/e2e/test_service.py` — e2e smoke: сервис поднимается и отдает предсказание (при наличии `MLFLOW_TRACKING_URI` и `DEFAULT_RUN_ID`).

## Мониторинг (внешние Prometheus/Grafana)

- Локально поднимается только сервис; `/metrics` уже отдает метрики в формате Prometheus.
- Во внешний Prometheus нужно добавить target: `<host>:8892/metrics` (scrape pull-модель).
- Внешняя Grafana строит дашборды из этого Prometheus.

Минимальные PromQL:

- p95 latency:
  `histogram_quantile(0.95, sum(rate(st25__service_request_duration_seconds_bucket[5m])) by (le, path))`
- RPS:
  `sum(rate(st25__service_requests_total[1m])) by (path, method)`
- Error rate:
  `sum(rate(st25__service_errors_total[5m])) by (path, status_code)`
- p99 inference:
  `histogram_quantile(0.99, sum(rate(st25__service_inference_duration_seconds_bucket[5m])) by (le))`
- model updates:
  `sum(increase(st25__service_model_update_total[1h])) by (source, status)`
