# Отчёт по домашнему заданию: Testing & Monitoring

## 1. Доработка кода сервиса (обработка ошибок)

Добавлена обработка следующих потенциально проблемных ситуаций:

1. **Невалидный вход / невалидный JSON** — при некорректном JSON или типах данных FastAPI/Pydantic возвращает HTTP 422 с описанием ошибок валидации.

2. **Переданы не все фичи для модели** — перед инференсом проверяются все необходимые для текущей модели фичи. Если какие-то из них отсутствуют (None), возвращается HTTP 400 со списком недостающих фичей.

3. **Невалидный run_id в ручке обновления модели** — при ошибке загрузки модели из MLflow (несуществующий run_id, проблемы с подключением) сервис возвращает HTTP 400 с описанием ошибки, не падая и не заменяя текущую модель.

4. **Пустой run_id** — проверка на пустую строку в `/updateModel`, возвращается HTTP 400.

5. **Модель не загружена** — если модель ещё не загружена при вызове `/predict`, возвращается HTTP 503.

6. **Ошибка предобработки данных** — при ошибках в `to_dataframe` возвращается HTTP 400 с описанием.

7. **Ошибка инференса модели** — при ошибке `predict_proba` возвращается HTTP 500 с описанием.

8. **Глобальный обработчик исключений** — перехват непредвиденных ошибок для предотвращения падения сервиса, логирование и возврат HTTP 500.

9. **Ошибка загрузки модели при старте** — сервис логирует ошибку, но продолжает работу.

## 2. Тесты

Тесты расположены в `tests/test_service.py`. Покрывают 4 категории:

### Тесты предобработки данных (`TestPreprocessing`)
- `test_to_dataframe_all_columns` — корректное создание DataFrame из всех колонок
- `test_to_dataframe_subset_columns` — выбор подмножества колонок
- `test_to_dataframe_none_columns_uses_all` — при `needed_columns=None` используются все колонки
- `test_to_dataframe_ignores_unknown_columns` — неизвестные колонки игнорируются

### Тесты загрузки и инференса модели (`TestModelInference`)
- `test_mock_model_predict_proba` — проверка формата выхода `predict_proba`
- `test_model_set_and_get` — загрузка модели и получение состояния
- `test_model_features_property` — проверка свойства `features`

### Тесты хэндлеров (`TestHandlers`)
- `test_health_endpoint` — эндпоинт `/health` возвращает 200
- `test_predict_success` — успешный прогноз
- `test_predict_missing_required_features` — ошибка при недостающих фичах (400)
- `test_update_model_invalid_run_id` — ошибка при невалидном run_id (400)
- `test_update_model_empty_run_id` — ошибка при пустом run_id (400)
- `test_update_model_success` — успешное обновление модели
- `test_predict_invalid_json` — невалидный JSON (422)
- `test_metrics_endpoint` — эндпоинт `/metrics` возвращает метрики Prometheus

### End-to-end тест (`TestE2E`)
- `test_full_predict_flow` — полный цикл: health check → predict → update model → predict с новой моделью

## 3. Мониторинг (Prometheus метрики)

Метрики доступны по эндпоинту `/metrics`. Сервис поднимается на порту 8890.

### Технические метрики работы сервиса
| Метрика | Тип | Описание |
|---------|-----|----------|
| `http_requests_total` | Counter | Общее число HTTP-запросов (method, endpoint, status) |
| `http_request_duration_seconds` | Histogram | Время ответа сервиса (с разбивкой по перцентилям) |
| `http_errors_total` | Counter | Количество ошибок по типу (4xx, 5xx) |
| `process_cpu_usage_percent` | Gauge | Текущее использование CPU процессом |
| `process_memory_usage_bytes` | Gauge | Текущее использование памяти процессом |

### Метрики, связанные с входными данными
| Метрика | Тип | Описание |
|---------|-----|----------|
| `preprocessing_duration_seconds` | Histogram | Время предобработки данных |
| `feature_values` | Histogram | Распределение значений числовых фичей |

### Метрики работы модели
| Метрика | Тип | Описание |
|---------|-----|----------|
| `inference_duration_seconds` | Histogram | Время инференса модели |
| `predictions_total` | Counter | Количество предсказаний по классам (0/1) |
| `prediction_probability` | Histogram | Распределение вероятностей предсказаний |

### Метрики информации о модели
| Метрика | Тип | Описание |
|---------|-----|----------|
| `model_info` | Gauge | Информация о текущей модели (run_id, model_type, features) |
| `model_updates_total` | Counter | Количество обновлений модели |

Все Histogram-метрики поддерживают перцентили (quantile 0.75, 0.90, 0.95, 0.99, 0.999) через стандартные бакеты Prometheus.

## 4. Визуализации в Grafana

Необходимо создать дашборд в Grafana с визуализациями для каждого блока метрик:

- **Технические**: RPS (rate of `http_requests_total`), Latency percentiles (histogram_quantile), Error rate, CPU & Memory usage
- **Данные**: Preprocessing time, Feature value distributions
- **Модель**: Inference time percentiles, Prediction class distribution, Probability distribution
- **Информация о модели**: Current model info (run_id, type, features), Model update events

## 5. Алертинг

Рекомендуемые алерты (настраиваются в Grafana):

1. **Время ответа сервиса** — p95 latency > 1s
2. **Время инференса модели** — p95 inference > 500ms
3. **Число 5xx ошибок** — rate > 0.1 req/s
4. **Использование памяти** — memory > 1GB
5. **Изменение распределения предсказаний** — доля класса 1 > 80% или < 20%
6. **Изменение вероятностей модели** — средняя вероятность отклоняется от baseline

## 6. Мониторинг дрифта (Evidently)

Реализован модуль `ml_service/drift.py` с классом `DriftMonitor`:

- При каждом вызове `/predict` собираются входные данные и предсказания
- По достижении `DRIFT_BATCH_SIZE` (по умолчанию 100) записей формируется отчёт Evidently
- Используется `DataDriftPreset` для обнаружения сдвига данных
- Первый батч сохраняется как reference data
- Отчёты отправляются на удалённый сервер Evidently (`EVIDENTLY_URL`)
- Крон реализован через `asyncio.ensure_future` с периодом `DRIFT_INTERVAL_SECONDS` (по умолчанию 300 секунд)

Конфигурация через переменные окружения:
- `EVIDENTLY_URL` — URL сервера Evidently
- `EVIDENTLY_PROJECT_ID` — ID проекта в Evidently
- `DRIFT_BATCH_SIZE` — минимальный размер батча для формирования отчёта
- `DRIFT_INTERVAL_SECONDS` — интервал проверки в секундах
