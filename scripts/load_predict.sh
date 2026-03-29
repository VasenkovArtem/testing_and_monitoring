#!/usr/bin/env bash
# Нагрузочные запросы к POST /predict: успешные (все фичи как в e2e) и ошибки для метрик.
# Использование:
#   BASE_URL=http://158.160.71.215:8892 ./scripts/load_predict.sh
#   OK=500 MISS=200 BAD=50 WRONG_METHOD=20 ./scripts/load_predict.sh

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8892}"
OK_COUNT="${OK:-1000}"
MISS_COUNT="${MISS:-100}"
BAD_COUNT="${BAD:-50}"
WRONG_METHOD_COUNT="${WRONG_METHOD:-20}"

# Полное тело как в tests/e2e/test_service.py (все поля PredictRequest / Adult-пример)
PREDICT_OK='{"age":39,"workclass":"State-gov","fnlwgt":77516,"education":"Bachelors","education.num":13,"marital.status":"Never-married","occupation":"Adm-clerical","relationship":"Not-in-family","race":"White","sex":"Male","capital.gain":2174,"capital.loss":0,"hours.per.week":40,"native.country":"United-States"}'

# 422: не хватает обязательных для модели признаков (см. app.predict + MissingRequiredFeatures)
PREDICT_MISSING='{"age":39,"education":"Bachelors"}'

# 422: неверный тип (Pydantic)
PREDICT_BAD_TYPE='{"age":"not_a_number","workclass":"Private","fnlwgt":1,"education":"HS-grad","education.num":9,"marital.status":"Never-married","occupation":"Other-service","relationship":"Not-in-family","race":"White","sex":"Male","capital.gain":0,"capital.loss":0,"hours.per.week":40,"native.country":"United-States"}'

post_predict() {
  local body=$1
  curl -sS -o /dev/null -w "%{http_code}" -X POST "${BASE_URL}/predict" \
    -H 'Content-Type: application/json' \
    -d "${body}"
  echo
}

echo "BASE_URL=${BASE_URL}"
echo "OK predicts: ${OK_COUNT}"
for _ in $(seq 1 "${OK_COUNT}"); do
  post_predict "${PREDICT_OK}" || true
done

echo "422 missing features: ${MISS_COUNT}"
for _ in $(seq 1 "${MISS_COUNT}"); do
  post_predict "${PREDICT_MISSING}" || true
done

echo "422 validation (bad type): ${BAD_COUNT}"
for _ in $(seq 1 "${BAD_COUNT}"); do
  post_predict "${PREDICT_BAD_TYPE}" || true
done

echo "405 wrong method GET /predict: ${WRONG_METHOD_COUNT}"
for _ in $(seq 1 "${WRONG_METHOD_COUNT}"); do
  curl -sS -o /dev/null -w "%{http_code}\n" "${BASE_URL}/predict" || true
done

echo "done"
