#!/usr/bin/env bash
# Генерирует 2 фазы трафика для /predict:
# 1) reference-подобное распределение
# 2) drift-распределение (сдвиг числовых и категориальных фичей)
#
# Пример:
#   BASE_URL=http://127.0.0.1:8892 ./scripts/drift_load.sh
#   REFERENCE_COUNT=250 DRIFT_COUNT=250 ./scripts/drift_load.sh

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8892}"
REFERENCE_COUNT="${REFERENCE_COUNT:-300}"
DRIFT_COUNT="${DRIFT_COUNT:-300}"
SLEEP_MS="${SLEEP_MS:-0}"

post_predict() {
  local body=$1
  curl -sS -o /dev/null -w "%{http_code}" \
    -X POST "${BASE_URL}/predict" \
    -H 'Content-Type: application/json' \
    -d "${body}"
}

sleep_if_needed() {
  if [[ "${SLEEP_MS}" -gt 0 ]]; then
    # shellcheck disable=SC2059
    sleep "$(printf "0.%03d" "${SLEEP_MS}")"
  fi
}

make_reference_payload() {
  # Распределение, близкое к "обычному" профилю.
  local age=$((28 + RANDOM % 20))                # 28..47
  local fnlwgt=$((60000 + RANDOM % 140000))      # 60k..200k
  local edu_num=$((9 + RANDOM % 6))              # 9..14
  local hours=$((35 + RANDOM % 11))              # 35..45
  local cap_gain=0
  if (( RANDOM % 10 == 0 )); then
    cap_gain=$((1000 + RANDOM % 3000))           # редкие умеренные gain
  fi
  local cap_loss=0

  local workclass="Private"
  local education="HS-grad"
  local marital="Married-civ-spouse"
  local occupation="Craft-repair"
  local relationship="Husband"
  local race="White"
  local sex="Male"
  local native_country="United-States"

  printf '{"age":%d,"workclass":"%s","fnlwgt":%d,"education":"%s","education.num":%d,"marital.status":"%s","occupation":"%s","relationship":"%s","race":"%s","sex":"%s","capital.gain":%d,"capital.loss":%d,"hours.per.week":%d,"native.country":"%s"}' \
    "${age}" "${workclass}" "${fnlwgt}" "${education}" "${edu_num}" "${marital}" "${occupation}" "${relationship}" "${race}" "${sex}" "${cap_gain}" "${cap_loss}" "${hours}" "${native_country}"
}

make_drift_payload() {
  # Явно сдвинутое распределение:
  # - возраст и часы работы выше
  # - чаще non-zero capital.gain
  # - другие категориальные значения
  local age=$((48 + RANDOM % 17))                # 48..64
  local fnlwgt=$((180000 + RANDOM % 220000))     # 180k..400k
  local edu_num=$((13 + RANDOM % 4))             # 13..16
  local hours=$((50 + RANDOM % 16))              # 50..65
  local cap_gain=$((5000 + RANDOM % 25000))      # часто высокий gain
  local cap_loss=$((RANDOM % 2 == 0 ? 0 : (500 + RANDOM % 3000)))

  local workclass="Self-emp-inc"
  local education="Masters"
  local marital="Never-married"
  local occupation="Exec-managerial"
  local relationship="Not-in-family"
  local race="Asian-Pac-Islander"
  local sex="Female"
  local native_country="India"

  printf '{"age":%d,"workclass":"%s","fnlwgt":%d,"education":"%s","education.num":%d,"marital.status":"%s","occupation":"%s","relationship":"%s","race":"%s","sex":"%s","capital.gain":%d,"capital.loss":%d,"hours.per.week":%d,"native.country":"%s"}' \
    "${age}" "${workclass}" "${fnlwgt}" "${education}" "${edu_num}" "${marital}" "${occupation}" "${relationship}" "${race}" "${sex}" "${cap_gain}" "${cap_loss}" "${hours}" "${native_country}"
}

run_phase() {
  local phase_name=$1
  local count=$2
  local generator=$3
  local ok=0
  local fail=0

  echo "Phase: ${phase_name}, requests: ${count}"
  for _ in $(seq 1 "${count}"); do
    payload="$(${generator})"
    code="$(post_predict "${payload}" || true)"
    if [[ "${code}" == "200" ]]; then
      ok=$((ok + 1))
    else
      fail=$((fail + 1))
    fi
    sleep_if_needed
  done
  echo "Phase ${phase_name} done: 200=${ok}, non-200=${fail}"
}

echo "BASE_URL=${BASE_URL}"
echo "REFERENCE_COUNT=${REFERENCE_COUNT}, DRIFT_COUNT=${DRIFT_COUNT}, SLEEP_MS=${SLEEP_MS}"

run_phase "reference" "${REFERENCE_COUNT}" make_reference_payload
run_phase "drift" "${DRIFT_COUNT}" make_drift_payload

echo "done"
