# Отчёт: доработка ML-сервиса

## 1. Обработка ошибок

### Обработанные ситуации

1. **Модель не загружена** - `/predict` и `/health` возвращают `503`, если `model` равен `None` (сервис ещё стартует или загрузка упала).

2. **Невалидный `run_id` в `/updateModel`** - пустая строка → `422`; MLflow бросает `MlflowException` (run не найден, артефакт отсутствует, неверный tracking URI) → `404`; любое другое исключение → `500`. Во всех случаях сбоя старая модель продолжает работать - подмены не происходит.

3. **Отсутствующие или null-фичи** - после сборки датафрейма проверяется, не являются ли все значения обязательного столбца null; возвращает `422` со списком отсутствующих фичей.

4. **Неверный тип поля на входе** - Pydantic автоматически валидирует типы; нечисловое значение в поле `age`, неверные типы для числовых полей → `422` с детальным описанием ошибки по каждому полю.

5. **Падение при предобработке** - `to_dataframe` обёрнута в `try/except`; если что-то пошло не так (AttributeError, несовпадение типов) → `422 Feature preprocessing error`.

6. **Падение при инференсе** - `predict_proba` обёрнута в `try/except`; если модель сама бросает исключение → `500 Model inference error`.

7. **Лишние / неизвестные поля в запросе** - Pydantic по умолчанию игнорирует дополнительные поля; краша не происходит.

8. **`/health` при незагруженной модели** - возвращает `503` вместо исходного `200` с null run_id.

---

## 2. Тесты

Все тесты находятся в `tests/test_service.py`.

### `TestToDataframe` - юнит-тесты предобработки

| Тест | Что проверяет |
|------|---------------|
| `test_all_features_present` | Полный валидный запрос → DataFrame со всеми 14 колонками фичей |
| `test_needed_columns_subset` | `needed_columns` корректно фильтрует колонки |
| `test_none_values_handled` | Пустой запрос → None-значения в DataFrame, без краша |
| `test_dot_to_underscore_mapping` | `education.num` маппится в атрибут `education_num` |
| `test_unknown_needed_columns_ignored` | Колонки не из `FEATURE_COLUMNS` тихо пропускаются |

### `TestModelContainer` - юнит-тесты класса `Model`

| Тест | Что проверяет |
|------|---------------|
| `test_initial_state_is_none` | Новый контейнер имеет `model=None, run_id=None` |
| `test_set_updates_model` | `set()` сохраняет модель и run_id |
| `test_features_from_model` | Property `features` читает `feature_names_in_` |
| `test_features_empty_when_no_model` | Нет краша, если модель не загружена |
| `test_set_raises_propagates` | Исключения из `load_model` пробрасываются наружу |

### `TestHealthEndpoint`

| Тест | Что проверяет |
|------|---------------|
| `test_health_ok` | 200 + корректный JSON при загруженной модели |
| `test_health_503_when_no_model` | 503, если модель равна None |

### `TestPredictEndpoint`

| Тест | Что проверяет |
|------|---------------|
| `test_predict_returns_class_0` | Вероятность < 0.5 → prediction=0 |
| `test_predict_returns_class_1` | Вероятность > 0.5 → prediction=1 |
| `test_predict_probability_boundary` | Вероятность = 0.5 → prediction=1 (порог ≥) |
| `test_predict_no_model_returns_503` | 503, если модель не загружена |
| `test_predict_empty_body` | Пустое тело не вызывает краша (все поля опциональны) |
| `test_predict_invalid_field_type` | `age="not-an-int"` → 422 |
| `test_predict_extra_fields_ignored` | Неизвестные доп. поля → 200, без краша |

### `TestUpdateModelEndpoint`

| Тест | Что проверяет |
|------|---------------|
| `test_update_model_success` | Валидный run_id → 200 + вызов `MODEL.set` |
| `test_update_model_invalid_run_id` | MlflowException → 404 |
| `test_update_model_empty_run_id` | Пустая строка → 422 |
| `test_update_model_missing_run_id` | Отсутствующее поле → 422 |
| `test_update_model_server_error` | RuntimeError → 500 |

### `TestMetricsEndpoint`

| Тест | Что проверяет |
|------|---------------|
| `test_metrics_endpoint_returns_text` | 200 + в теле ответа есть названия prometheus-метрик |

---

## 3. Метрики

Все метрики доступны по `GET /metrics` в формате Prometheus text format.

### Технические / HTTP-метрики

| Метрика | Тип | Лейблы | Описание |
|---------|-----|--------|----------|
| `http_requests_total` | Counter | `method, endpoint, status_code` | Суммарное число HTTP-запросов |
| `http_request_duration_seconds` | Histogram | `endpoint` | Латентность запросов; бакеты от 1 мс до 10 с; перцентили через `histogram_quantile` - p75/p90/p95/p99/p99.9 |

### Метрики, связанные с данными / предобработкой

| Метрика | Тип | Лейблы | Описание |
|---------|-----|--------|----------|
| `predict_preprocess_duration_seconds` | Histogram | - | Время сборки DataFrame из запроса |
| `feature_value` | Histogram | `feature` | Распределение значений числовых фичей (age, fnlwgt, capital.gain, capital.loss, education.num, hours.per.week) |

### Метрики работы модели

| Метрика | Тип | Лейблы | Описание |
|---------|-----|--------|----------|
| `model_inference_duration_seconds` | Histogram | - | Время вызова `predict_proba()` |
| `predict_total_duration_seconds` | Histogram | - | Предобработка + инференс суммарно |
| `model_prediction_total` | Counter | `prediction` | Счётчик предсказаний класса 0 и класса 1 |
| `model_prediction_probability` | Histogram | - | Распределение предсказанных вероятностей (бакеты 0–1 с шагом 0.1) |

### Метрики информации о модели и её обновлениях

| Метрика | Тип | Лейблы | Описание |
|---------|-----|--------|----------|
| `model_update_total` | Counter | - | Число успешных вызовов `/updateModel` |
| `model_current_run_id_info` | Gauge | `run_id` | Всегда 1; текущий run_id хранится в лейбле |
| `model_current_type_info` | Gauge | `model_type` | Всегда 1; имя класса estimator'а в лейбле |
| `model_current_features_info` | Gauge | `feature` | По одному гейджу на каждую фичу; все выставлены в 1 |

По всем Histogram-метрикам перцентили вычисляются через `histogram_quantile(0.75/0.90/0.95/0.99/0.999, ...)`.

---

## 4. Дашборды в Grafana

Файл дашборда: `monitoring/grafana/dashboards/ml_service.json`  
Загружается автоматически при старте контейнера через provisioning.

### Блок 1 - Технические метрики (панели 1–5)

- **Request Rate** - `rate(http_requests_total[1m])` с разбивкой по endpoint и status_code
- **HTTP Latency Percentiles** - p75/p90/p95/p99/p99.9 через `histogram_quantile`
- **Error Rate** - скорость 4xx и 5xx ответов раздельно
- **Total Requests** (stat) - накопленный счётчик запросов
- **Model Updates** (stat) - накопленный счётчик обновлений модели

### Блок 2 - Метрики данных (панели 10–13)

- **Preprocess Latency Percentiles** - p75–p99.9 времени предобработки
- **Feature Distribution: age** - p50/p90/p99 значений фичи age
- **Feature Distribution: hours.per.week** - p50/p90/p99 значений фичи hours.per.week
- **Feature Distribution: capital.gain** - p50/p90/p99 значений фичи capital.gain

### Блок 3 - Метрики модели (панели 20–23)

- **Inference Latency Percentiles** - p75–p99.9 времени инференса
- **Prediction Class Distribution** - скорость предсказаний класса 0 vs класса 1
- **Probability Distribution** - p25/p50/p75/p95 предсказанных вероятностей
- **Total Predict Latency** - сквозная латентность /predict, p75–p99.9

### Блок 4 - Информация о модели (панели 30–33)

- **Current run_id** (stat, текст из лейбла)
- **Current Model Type** (stat, тип модели из лейбла)
- **Model Update Events** (timeseries, накопленный счётчик)
- **Features Used by Current Model** (таблица всех фичей текущей модели)