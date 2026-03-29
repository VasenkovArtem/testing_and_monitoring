# MLflow + FastAPI service

Сервис на FastAPI, который:
- при старте приложения загружает ML‑модель из MLflow
- имеет хэндлер `POST /predict` — принимает на вход признаки
- имеет хэндлер `POST /updateModel`, который принимает `run_id` и подменяет текущую модель на модель из этого run
- отдаёт метрики Prometheus на `GET /metrics` (префикс в коде: `ml_*`)

## Переменные окружения

- **`MLFLOW_TRACKING_URI`**: URI вашего MLflow Tracking Server (например, `http://158.160.2.37:5000/`)
- **`DEFAULT_RUN_ID`**: модель загрузится из запуска с этим ID
- опционально для Evidently: `EVIDENTLY_URL`, `EVIDENTLY_PROJECT_ID`, `EVIDENTLY_*`

## Запуск

```bash
export MLFLOW_TRACKING_URI=http://158.160.2.37:5000/
export DEFAULT_RUN_ID=<your_run_id>
docker compose up --build
```

Сервис с хоста: `http://<ip>:1488` (маппинг `1488:8890`).

Локально без Docker:

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8890
```

## Grafana: дашборд из JSON

В каталоге **`grafana/dashboard.json`** лежит готовая модель дашборда под метрики стенда курса с префиксом **`bor_ml_service_*`** (запросы в обработке, p95 инференса, доступность модели).

Импорт в Grafana: **Dashboards → New → Import** — загрузить файл или вставить содержимое JSON; datasource — **Prometheus**. Подробности и ограничения прав доступа — в **`report.md`**.

## Алертинг (Discord)

В курсовой Grafana SMTP для почты может быть отключён; уведомления настроены через **Discord**: в канале создаётся **Webhook**, в Grafana (**Alerting → Contact points**) добавляется интеграция **Discord** с URL вебхука, в **Notification policies** выбирается этот contact point. Правила — в **Alerting → Alert rules** (не менее пяти по заданию). Детали — в **`report.md`**.

## Тесты

```bash
python -m pytest tests -v
```

Отчёт по ДЗ: **`report.md`**.
