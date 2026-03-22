# Обработка ошибок

## Реализованные проверки

0. **Невалидный вход (pydantic)**  
   Автоматически обрабатывается FastAPI/Pydantic → 422 при неверных типах, некорректном JSON.

1. **Не переданы фичи для модели**  
   Проверка: `if df.isna().any().any()` в `/predict`  
   Исключение: `InputContainsNan` → 422  
   Сообщение: "Input contains missing values (NaN). All required features must be provided."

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
