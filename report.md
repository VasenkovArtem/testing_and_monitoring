## 1. Отказоустойчивость и валидация

Реализация сосредоточена в ml_service/app.py, предобработка признаков — в ml_service/features.py.

### Валидация входа (Pydantic и парсинг JSON)

- POST /predict: тело запроса читается как JSON (await request.json()). Обёртка PredictPayload принимает опциональное поле features и произвольные дополнительные ключи (extra='allow'), чтобы набор полей мог соответствовать фичам текущей загруженной модели, а не фиксированной схеме.
- POST /updateModel: тело валидируется через UpdateModelRequest (обязательный строковый run_id).
- UpdateModelRequest в ml_service/schemas.py по-прежнему описывает контракт для горячей подмены модели.

### HTTP-коды и типовые ситуации

| Ситуация | Поведение |
|----------|-----------|
| Невалидный JSON или тело не удаётся разобрать | 400, текст вида «Invalid JSON body» / «Invalid request body» |
| Ошибка Pydantic при разборе payload | 400, «Request payload validation failed» |
| Вложенное поле features не является объектом | 400, «features must be an object» |
| Модель ещё не загружена | 503, «Model is not loaded yet» |
| Не хватает признаков, требуемых feature_names_in_ текущей модели | 400, деталь с перечнем отсутствующих фич |
| Ошибка сборки DataFrame / неизвестные или неконсистентные признаки | 400, «Invalid request: missing or unknown features» |
| Несовпадение типов при приведении (число/категория) | 400, «Invalid feature types» |
| Падение predict_proba или иная внутренняя ошибка инференса | 500, «Model prediction failed» |
| Ошибка загрузки модели из MLflow при /updateModel | 404 при признаках «ресурс не найден» (в т.ч. MlflowException с HTTP 404, строки с not found, 404, resource_does_not_exist и т.п.); 400 при HTTP 400 от MLflow; 500 в прочих случаях |

Функция _http_exception_for_mlflow_load отделяет типичные клиентские ошибки (404/400) от прочих сбоев загрузки артефакта.

### Предобработка (ml_service/features.py)

- В to_dataframe для каждой колонки, ожидаемой пайплайном, поддерживаются имя с точкой (например education.num) и алиас с подчёркиванием (education_num).
- Числовые признаки приводятся к float; булевы и None для числовых колонок дают контролируемую ошибку типа.
- Категориальные значения приводятся к строке; структуры вроде списков/слов для категории отклоняются.

---

## 2. Тестирование (Step 2)

Файл: tests/test_app.py. Используются TestClient, фикстуры pytest, unittest.mock.patch для вызовов MLflow (ml_service.model.load_model) и отключения фонового дрифта (start_drift_cron) в тестах.

| Тест | Что проверяет |
|------|----------------|
| test_predict_preprocess_keeps_only_model_features | После POST /predict в мок predict_proba попадает DataFrame только с колонками модели (age, education.num, sex). Лишние ключи в JSON (unused_tracking_id, debug) не попадают в матрицу признаков. |
| test_predict_success_response_shape | При успешном ответе тело JSON содержит ровно prediction и probability, значения в допустимых диапазонах, порог 0.5 для бинарного класса соблюдён. |
| test_update_model_invalid_run_id_returns_client_error | При падении load_model с сообщением про отсутствие run возвращается 400 или 404 (как в маппинге HTTP-исключений). |
| test_predict_missing_features_returns_400 | Неполный набор признаков даёт 400, в detail есть упоминание missing. |
| test_e2e_startup_default_model_and_predict | Lifespan поднимает модель с DEFAULT_RUN_ID, GET /health отдаёт run_id, POST /predict с вложенным объектом features возвращает ожидаемую метку и вероятность. |

Фикстура reset_global_model сбрасывает глобальный MODEL и буфер current_data_requests (Step 4), чтобы тесты не влияли друг на друга.

---

## 3. Метрики Prometheus (Step 3)

Экспорт: GET /metrics (формат Prometheus text, generate_latest). Определения: ml_service/metrics.py.

Сбор CPU/RAM обновляется при запросе /metrics (через psutil).

### Технические метрики

| Имя метрики | Тип | Лейблы (если есть) | Назначение |
|-------------|-----|---------------------|------------|
| http_requests_total | Counter | method, endpoint | Счётчик запросов к инструментированным ручкам (/predict, /updateModel) |
| http_request_duration_seconds | Histogram | method, endpoint | Длительность обработчика (стена); перцентили в Prometheus через histogram_quantile (p75–p99.9) |
| http_errors_total | Counter | method, endpoint, status_code | Ответы, завершившиеся выбросом HTTPException из обработчика |
| ml_process_cpu_percent | Gauge | нет | Загрузка CPU процесса (снимок на момент скрейпа; префикс ml_, чтобы не конфликтовать с коллекторами зависимостей) |
| ml_process_resident_memory_bytes | Gauge | нет | RSS процесса в байтах |

### Данные (предобработка и вход)

| Имя метрики | Тип | Лейблы | Назначение |
|-------------|-----|--------|------------|
| ml_preprocess_duration_seconds | Histogram | endpoint | Время этапа маппинга фич и сборки DataFrame на /predict |
| ml_numeric_feature_value | Histogram | feature_name | Распределение значений числовых входных признаков (по имени колонки) |

### Модель

| Имя метрики | Тип | Лейблы | Назначение |
|-------------|-----|--------|------------|
| ml_inference_duration_seconds | Histogram | endpoint | Длительность predict_proba |
| ml_prediction_probability | Histogram | endpoint | Распределение предсказанной вероятности (положительный класс или единственный выход) |
| ml_predictions_total | Counter | class_label | Счётчик предсказанных классов (0, 1 и т.д.) |

### Статус модели

| Имя метрики | Тип | Лейблы | Назначение |
|-------------|-----|--------|------------|
| ml_active_model | Info | задаётся через .info({...}) как набор ключей: run_id, model_type, features | Метаданные активной модели после загрузки и после успешного /updateModel |

В экспорте Prometheus для типа Info обычно появляется семейство с суффиксом _info и перечисленными выше лейблами.