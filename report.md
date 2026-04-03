# Report: testing_and_monitoring

## 1) Доработки надёжности и отказоустойчивости

Добавлена обработка следующих проблемных ситуаций:

1. В `POST /predict` не переданы обязательные фичи для текущей модели (или переданы `null`):
   - запрос валидируется по `MODEL.features`;
   - сервис возвращает `422` и список `missing_features`.
2. Модель ещё не загружена:
   - `POST /predict` возвращает `503` с сообщением `Model is not loaded yet`.
3. Передан невалидный `run_id`:
   - на уровне схемы запроса `POST /updateModel` добавлен pattern `^[0-9a-f]{32}$`;
   - на уровне контейнера модели добавлена дополнительная проверка формата.
4. В `POST /updateModel` указан `run_id`, который не удаётся загрузить из MLflow:
   - ошибка перехватывается, сервис возвращает `400`;
   - текущая рабочая модель не перетирается неуспешной загрузкой.
5. Ошибка во время инференса (`predict_proba`):
   - исключение перехватывается, сервис возвращает `500`;
   - процесс сервиса остаётся живым.
6. Ошибка загрузки модели на старте:
   - исключение логируется, сервис продолжает запуск;
   - модель можно загрузить позже через `POST /updateModel`.

## 2) Добавленные тесты

Реализованы тесты (pytest):

- `tests/test_features.py`
  - проверка `to_dataframe` (корректный порядок и выбор колонок);
  - проверка `get_missing_features` для `None`-значений.
- `tests/test_handlers.py`
  - успешный `POST /predict`;
  - `422`, если обязательная фича отсутствует;
  - `422` на невалидный формат `run_id`;
  - `400`, если обновление модели завершилось `ModelLoadError`;
  - `500`, если модель падает на `predict_proba`.
- `tests/test_integration.py`
  - сервис стартует, `GET /health` доступен;
  - сервис возвращает предсказание на `POST /predict`;
  - `/metrics` отдаёт Prometheus-метрики.

Для тестов используется мок загрузки модели из MLflow и фиктивная модель `DummyModel`.

## 3) Метрики (Prometheus)

В сервис добавлен endpoint `GET /metrics` и логирование метрик.

### Технические метрики

- `ml_service_requests_total{method,path}` — число входящих запросов.
- `ml_service_responses_total{method,path,status_code}` — статистика кодов ответа.
- `ml_service_request_latency_seconds_bucket{method,path,...}` — латентность HTTP-запросов.

Перцентили строятся в Grafana через `histogram_quantile`:
- `p75`: `histogram_quantile(0.75, sum(rate(ml_service_request_latency_seconds_bucket[5m])) by (le, path))`
- `p90`: `histogram_quantile(0.90, sum(rate(ml_service_request_latency_seconds_bucket[5m])) by (le, path))`
- `p95`: `histogram_quantile(0.95, sum(rate(ml_service_request_latency_seconds_bucket[5m])) by (le, path))`
- `p99`: `histogram_quantile(0.99, sum(rate(ml_service_request_latency_seconds_bucket[5m])) by (le, path))`
- `p999`: `histogram_quantile(0.999, sum(rate(ml_service_request_latency_seconds_bucket[5m])) by (le, path))`

### Метрики данных

- `ml_service_preprocess_latency_seconds_bucket` — время предобработки.
- `ml_service_feature_present_total{feature}` — сколько раз фича была непустой.
- `ml_service_feature_numeric_value_bucket{feature,...}` — распределение числовых фич.

### Метрики модели

- `ml_service_inference_latency_seconds_bucket` — время инференса.
- `ml_service_probability_bucket` — распределение вероятностей положительного класса.
- `ml_service_prediction_total{prediction}` — распределение предсказанных классов.

### Метрики текущей модели и обновлений

- `ml_service_model_updates_total{status}` — число попыток обновления (`success`/`failure`).
- `ml_service_model_info{run_id,model_type}` — активная модель в проде.
- `ml_service_model_feature_enabled{feature}` — фичи, требуемые текущей моделью.
- `ml_service_model_feature_count` — число фичей текущей модели.

### Метрики дрифта (Evidently job)

- `ml_service_drift_buffer_size` — текущий размер буфера событий.
- `ml_service_drift_report_total{status}` — статистика отправки отчётов в Evidently.

## 4) Grafana: дашборды и алерты

Панели, которые нужно создать в Grafana:

1. **Технические**
   - RPS: `sum(rate(ml_service_requests_total[1m]))`
   - 5xx rate: `sum(rate(ml_service_responses_total{status_code=~"5.."}[5m]))`
   - p75/p90/p95/p99/p999 latency по `ml_service_request_latency_seconds_bucket`.
2. **Данные**
   - p95 preprocessing latency;
   - распределения `ml_service_feature_numeric_value_bucket` по ключевым числовым фичам.
3. **Модель**
   - p95 inference latency;
   - распределение `ml_service_probability_bucket`;
   - соотношение классов из `ml_service_prediction_total`.
4. **Информация по модели**
   - текущий `run_id` и `model_type` через `ml_service_model_info`;
   - частота обновлений `ml_service_model_updates_total`;
   - число/список фич: `ml_service_model_feature_count`, `ml_service_model_feature_enabled`.

Рекомендуемые алерты (не менее 5):

1. p95 request latency выше порога (например 300ms).
2. p95 inference latency выше порога (например 100ms).
3. `rate(5xx)` больше 0 в течение `5m`.
4. Доля класса `1` резко ушла за рабочий диапазон.
5. Средняя вероятность модели ушла за рабочий диапазон.
6. Дополнительно: изменение статистики ключевой фичи (например `age` p95/p50).

Contact point для проверки срабатываний: Telegram, настройка по документации:
<https://grafana.com/docs/grafana/latest/alerting/configure-notifications/manage-contact-points/integrations/configure-telegram/>

## 5) Evidently: мониторинг дрифта

Реализация:

- После каждого успешного `POST /predict` в память добавляется запись:
  - фичи текущей модели;
  - `prediction`;
  - `probability`.
- Фоновая задача (`asyncio.create_task`) с заданным интервалом:
  - формирует `reference_data` и `current_data`;
  - строит отчёт `Report(metrics=[DataDriftPreset()])`;
  - отправляет run в Evidently через `RemoteWorkspace`.

Переменные окружения:

- `EVIDENTLY_URL` (например `http://158.160.2.37:8000/`)
- `EVIDENTLY_PROJECT_ID`
- `DRIFT_CHECK_INTERVAL_SECONDS`
- `DRIFT_REFERENCE_SIZE`
- `DRIFT_CURRENT_SIZE`
- `DRIFT_BUFFER_MAX_SIZE`
