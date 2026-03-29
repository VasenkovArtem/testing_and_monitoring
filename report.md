# Отчёт по домашнему заданию

## Потеря доступа к ВМ

В связи со сменой работы и сдачей рабочего ноутбука у меня не было доступа к учебной ВМ. Поэтому мне не удалось развернуть свой инстанс с кодом из репозитория на этой ВМ и проверить попадание моих метрик с префиксом **`ml_*`** в общий Prometheus курса.

В **Grafana/Prometheus** курса для визуализации и алертов я использовала уже существующие на стенде метрики с префиксом **`bor_ml_service_*`**. 

---

## 1. Доработка кода и обработка ошибок

Добавлена обработка и явные ответы API для следующих ситуаций (и других сбоев по цепочке MLflow/инференса):

| Ситуация | Поведение |
|----------|-----------|
| Невалидный JSON / несоответствие схеме тела запроса | `422` и стандартный `detail` от FastAPI / Pydantic |
| Не переданы все признаки, требуемые текущей моделью (`None` для обязательного поля) | `422`, `detail`: `missing_required_features` и список признаков |
| Ошибка предобразования входа в DataFrame | `422` с текстом причины |
| Модель не загружена или нет списка признаков | `503` |
| Сбой инференса (`predict_proba`) | `500` с кратким описанием |
| Невалидный `run_id` в `/updateModel` (пустой, слишком длинный, не похож на MLflow UUID/hex) | `422` |
| Run не найден в MLflow при смене модели | `404` (и по тексту ошибки MLflow) |
| Прочие ошибки MLflow при загрузке модели | `502` |
| Прочие ошибки при загрузке артефакта | `502` |

Дополнительно: атомарный снимок `(модель, список фичей, run_id)` под блокировкой в `Model.inference_snapshot()`, чтобы исключить гонку при параллельном `/updateModel` и `/predict`.

Импорт `load_model` выполняется через модуль `ml_service.mlflow_utils`, чтобы при тестах корректно подменялась загрузка модели.

---

## 2. Тесты

| Файл / тест | Что проверяет |
|-------------|----------------|
| `tests/test_features.py` | Преобразование `PredictRequest` → DataFrame, подмножество колонок, словарь признаков |
| `tests/test_validation.py` | `validate_run_id`, `ensure_required_features` |
| `tests/test_api.py` | `/health`, `/metrics`, успешный `/predict`, отсутствие фичей → 422, невалидный `run_id` → 422, отсутствующий MLflow run при обновлении модели → 404 |

Запуск: `python -m pytest tests -v`

Покрыты критерии из задания: предобработка, загрузка/инференс (через мок MLflow), логика хэндлеров и валидация, подъём сервиса и сквозной сценарий предсказания.

---

## 3. Метрики в коде сервиса (Prometheus, `GET /metrics`)

В репозитории сервис экспортирует метрики с префиксом **`ml_*`** (эндпоинт в диапазоне портов **8890–8899** по заданию). Перечень: см. исходники `ml_service/metrics.py` — технические (`ml_http_*`, `ml_request_latency_*`, `ml_process_*`), данные (`ml_preprocess_*`, `ml_input_feature_value`), модель (`ml_inference_*`, `ml_predictions_*`, `ml_prediction_probability`, `ml_model_*` и т.д.). Перцентили для гистограмм считаются в Grafana через `histogram_quantile`.

На стенде курса для дашборда и алертов использовались метрики **`bor_ml_service_*`**, доступные в общем Prometheu.

---

## 4. Grafana: дашборд из JSON и алерты через Discord

### Дашборд

Подготовлен файл **`grafana/dashboard.json`** — JSON-модель дашборда с панелями **Time series** по запросам к:

- `bor_ml_service_in_progress_requests`
- `histogram_quantile(0.95, …)` по `bor_ml_service_inference_duration_seconds_bucket`
- `bor_ml_service_current_model_available`

### Алертинг

1. В канале Discord создан **Webhook** (URL вида `https://discord.com/api/webhooks/...`).
2. В Grafana: **Alerting → Contact points** — интеграция **Discord**, вставлен URL вебхука; тестовое уведомление приходит в канал.
3. **Alerting → Notification policies** — маршрутизация уведомлений на этот contact point.
4. **Alerting → Alert rules** — создано **не менее пяти** правил с запросами PromQL к метрикам `bor_ml_service_*` (например: инференс p95, доступность модели, in-progress запросы, категориальные/числовые фичи и т.д. по наличию рядов в Prometheus). Для демонстрации срабатывания пороги временно занижались; при переходе правила в состояние **Firing** в Discord приходило уведомление.

---

## 5. Evidently (дрейф фичей и предсказаний)

- В памяти накапливаются строки: признаки + `prediction` + `probability`
- Фоновая корутина (`asyncio.create_task`) с периодом `EVIDENTLY_REPORT_INTERVAL_SEC` строит отчёт `Report(metrics=[DataDriftPreset()])` по окнам reference/current и вызывает `RemoteWorkspace.add_run(project_id, result)`
- Переменные окружения: `EVIDENTLY_URL`, `EVIDENTLY_PROJECT_ID`, при необходимости `EVIDENTLY_MIN_ROWS`, `EVIDENTLY_REFERENCE_SIZE`, `EVIDENTLY_BUFFER_SIZE`

Без `EVIDENTLY_PROJECT_ID` отправка отключена (логируется при старте).
