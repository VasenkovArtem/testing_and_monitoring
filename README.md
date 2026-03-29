# MLflow + FastAPI service

Сервис на FastAPI, который:
- при старте приложения загружает ML‑модель из MLflow
- имеет хэндлер `POST /predict` &mdash; принимает на вход признаки
- имеет хэндлер `POST /updateModel`, который принимает `run_id` и подменяет текущую модель на модель из этого run

## Переменные окружения

- **`MLFLOW_TRACKING_URI`**: URI вашего MLflow Tracking Server (например, `http://158.160.2.37:5000/`)
- **`DEFAULT_RUN_ID`**: то модель загрузится из запуска с этим ID

## Запуск

Через docker compose:

```bash
export MLFLOW_TRACKING_URI=http://158.160.2.37:5000/
export DEFAULT_RUN_ID=<your_run_id>
docker compose up --build
```

Сервис будет доступен на `http://<ip>:1488`.

------

# Отчёт по повышению надёжности и отказоустойчивости сервиса

## Обработанные ситуации

### 1. Невалидный входные данные (Input Validation)
- **Ситуация:** Клиент отправляет запрос, не соответствующий схеме Pydantic (неверные типы данных, отсутствующие обязательные поля схемы).
- **Решение:** Добавлен глобальный `exception_handler` для `RequestValidationError`. Сервис возвращает HTTP **400 Bad Request** с детальным описанием ошибок валидации, вместо падения с ошибкой 500.
- **Файл:** `app.py`

### 2. Отсутствие необходимых признаков для модели (Missing Features)
- **Ситуация:** Модель требует определённый набор признаков (`feature_names_in_`), но в запросе некоторые из них имеют значение `None` (так как в схеме они опциональны).
- **Решение:** В ручке `/predict` добавлена проверка: если модель загружена, проверяется, что для всех признаков, требуемых моделью, в запросе переданы не-пустые значения. Если найдено `None`, возвращается HTTP **400 Bad Request**.
- **Файл:** `app.py` (функция `predict`)

### 3. Невалидный `run_id` при обновлении модели
- **Ситуация:** В ручку `/updateModel` передан `run_id`, которого не существует в MLflow, или артефакт модели повреждён/отсутствует.
- **Решение:** В `mlflow_utils.py` и `model.py` добавлена обработка `MlflowException`. В `app.py` перехватывается `ModelLoadingError` и `MlflowException`. 
  - Если ран не найден: HTTP **404 Not Found**.
  - Если артефакт битый: HTTP **400 Bad Request**.
- **Файл:** `app.py`, `model.py`, `mlflow_utils.py`

### 4. Недоступность MLflow (Network/Service Error)
- **Ситуация:** Сервис не может соединиться с сервером трекинга MLflow при загрузке или обновлении модели (сеть, сервер упал).
- **Решение:** Обобщённая обработка исключений при загрузке модели. Возвращается HTTP **502 Bad Gateway** или **503 Service Unavailable**, чтобы клиент понимал, что проблема на стороне инфраструктуры, а не в запросе.
- **Файл:** `app.py`, `mlflow_utils.py`

### 5. Модель не загружена (Service Unavailable)
- **Ситуация:** Запрос на предсказание пришёл до успешной загрузки модели (например, при старте) или модель не загрузилась из-за ошибки конфигурации.
- **Решение:** Проверка состояния `MODEL.get().model` перед вызовом `predict_proba`. Если модель `None`, возвращается HTTP **503 Service Unavailable**. Healthcheck endpoint `/health` также отражает статус `degraded`, если модель не загружена.
- **Файл:** `app.py`

### 6. Ошибка во время предсказания (Prediction Failure)
- **Ситуация:** Пайплайн модели выбрасывает исключение при обработке данных (например, несоответствие типов внутри sklearn pipeline, хотя валидация прошла).
- **Решение:** Блок `try-except` вокруг `model.predict_proba`. Ошибка логируется, клиенту возвращается HTTP **400 Bad Request** с сообщением об ошибке модели, чтобы избежать утечки внутренних трассировок (500).
- **Файл:** `app.py`

### 7. Ошибки конфигурации при старте
- **Ситуация:** Не заданы переменные окружения `MLFLOW_TRACKING_URI` или `DEFAULT_RUN_ID`.
- **Решение:** Явная проверка в `config.py` с логированием уровня `ERROR` перед поднятием `RuntimeError`. Это помогает оператору быстро понять причину падения контейнера.
- **Файл:** `config.py`

### 8. Логирование (Observability)
- **Ситуация:** Трудности с отладкой инцидентов в продакшене.
- **Решение:** Внедрено модульное логирование (`logging`) во все ключевые компоненты (`app`, `model`, `mlflow_utils`, `config`). Логируются успешные операции, предупреждения и ошибки с трассировкой (stack trace).
- **Файл:** Все файлы сервиса

----

## Тестирование сервиса

### Добавленные тесты

#### 1. Тесты предобработки данных (`test_features.py`)
- **`test_to_dataframe_all_columns`** — проверка конвертации запроса в DataFrame со всеми колонками
- **`test_to_dataframe_with_dotted_columns`** — проверка работы с колонками, содержащими точки (education.num, capital.gain)
- **`test_to_dataframe_with_none_values`** — проверка обработки отсутствующих значений (None)
- **`test_to_dataframe_empty_columns`** — проверка работы при пустом списке колонок

#### 2. Тесты модели (`test_model.py`)
- **`test_model_get_initial_state`** — проверка начального состояния контейнера модели
- **`test_model_set_success`** — проверка успешной загрузки модели
- **`test_model_set_failure`** — проверка обработки ошибок при загрузке модели
- **`test_model_features_property`** — проверка получения списка признаков модели
- **`test_model_features_empty_when_no_model`** — проверка возврата пустого списка при отсутствии модели
- **`test_model_thread_safety`** — проверка потокобезопасности операций с моделью

#### 3. Тесты хэндлеров (`test_app.py`)
- **`test_health_endpoint_ok`** — проверка health endpoint при загруженной модели
- **`test_health_endpoint_degraded`** — проверка health endpoint при незагруженной модели
- **`test_predict_success`** — проверка успешного предсказания
- **`test_predict_model_not_loaded`** — проверка ошибки 503 при отсутствии модели
- **`test_predict_missing_required_field`** — проверка ошибки 400 при отсутствии обязательных полей
- **`test_predict_invalid_input_type`** — проверка валидации типов входных данных
- **`test_update_model_success`** — проверка успешного обновления модели
- **`test_update_model_invalid_run_id`** — проверка ошибки при невалидном run_id
- **`test_update_model_not_found`** — проверка ошибки 404 при несуществующем run_id
- **`test_predict_model_prediction_error`** — проверка обработки ошибок во время предсказания

#### 4. End-to-End тесты (`test_e2e.py`)
- **`test_service_startup_and_health`** — проверка запуска сервиса и работы health endpoint
- **`test_full_prediction_flow`** — проверка полного цикла предсказания от запроса до ответа
- **`test_model_update_and_predict_flow`** — проверка обновления модели с последующим предсказанием
- **`test_error_handling_end_to_end`** — проверка обработки ошибок в end-to-end сценарии
- **`test_concurrent_requests`** — проверка обработки конкурентных запросов

### Запуск тестов

```bash
pytest tests/ -v
```

### Запустить тесты внутри контейнера
```bash
docker compose run --rm ml_service_student4 pytest tests/ -v
```

### Запросы для проверки сервиса

```bash
curl http://localhost:1489/health
```

{"status":"ok","run_id":"edfad2bc1f1e4681a4174ee5bb09bd35"}

```bash
curl -X POST http://localhost:1489/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education_num": 13,
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital_gain": 2174,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States"
  }'
```

{"prediction":0,"probability":0.01}

Эндпоинт метрик

```bash
curl http://localhost:1489/metrics | head -50
```

-----

# Отчёт по метрикам Prometheus для ML-сервиса

## Технические метрики

### Счётчики запросов
| Метрика | Тип | Описание | Лейблы |
|---------|-----|----------|--------|
| `ml_service_requests_total` | Counter | Общее количество запросов к сервису | `endpoint`, `method`, `status` |
| `ml_service_errors_total` | Counter | Количество ошибок по типам | `error_type`, `endpoint` |

### Время обработки запросов
| Метрика | Тип | Описание | Лейблы | Перцентили |
|---------|-----|----------|--------|------------|
| `ml_service_request_duration_seconds` | Histogram | Длительность обработки запроса | `endpoint`, `method` | 75%, 90%, 95%, 99%, 99.9% |


### Потребление ресурсов
| Метрика | Тип | Описание |
|---------|-----|----------|
| `ml_service_memory_usage_bytes` | Gauge | Потребление памяти процессом (в байтах) |
| `ml_service_cpu_usage_percent` | Gauge | Загрузка CPU процессом (в процентах) |

> Ресурсные метрики обновляются каждые 30 секунд в фоновом режиме.

## Метрики входных данных

### Предобработка данных
| Метрика | Тип | Описание | Перцентили |
|---------|-----|----------|------------|
| `ml_service_preprocessing_duration_seconds` | Histogram | Время конвертации запроса в DataFrame | 75%, 90%, 95%, 99%, 99.9% |

### Статистика фичей
| Метрика | Тип | Описание | Лейблы |
|---------|-----|----------|--------|
| `ml_service_feature_value` | Summary | Статистика значений числовых фичей (count, sum, quantiles) | `feature_name` |
| `ml_service_missing_values_total` | Counter | Количество пропущенных значений | `feature_name` |

> Summary-метрики автоматически рассчитывают квантили 0.5, 0.9, 0.99 на стороне клиента.

## Метрики работы модели

### Инференс
| Метрика | Тип | Описание | Лейблы | Перцентили |
|---------|-----|----------|--------|------------|
| `ml_service_inference_duration_seconds` | Histogram | Время выполнения model.predict_proba() | - | 75%, 90%, 95%, 99%, 99.9% |

### Статистика предсказаний
| Метрика | Тип | Описание | Лейблы |
|---------|-----|----------|--------|
| `ml_service_prediction_probability` | Summary | Распределение вероятностей предсказаний | `prediction_class` |
| `ml_service_predictions_total` | Counter | Количество предсказаний по классам | `predicted_class`, `threshold` |

## Метрики обновления модели

### События обновления
| Метрика | Тип | Описание | Лейблы |
|---------|-----|----------|--------|
| `ml_service_model_updates_total` | Counter | Количество попыток обновления модели | `status` (success/failure) |

### Информация о текущей модели
| Метрика | Тип | Описание | Лейблы |
|---------|-----|----------|--------|
| `ml_service_current_model_run_id_info` | Gauge | Идентификатор активной модели | `run_id`, `model_type` |
| `ml_service_model_features_count` | Gauge | Количество фичей, требуемых моделью | - |

-----

# Нагрузить сервис

```bash
# сделать скрипт исполняемым
chmod +x load_test.sh

# запуск с настройками по умолчанию (5 минут)
./load_test.sh

# с кастомными параметрами
DURATION=30 DELAY=1 BASE_URL=http://localhost:1489 ./load_test.sh
```