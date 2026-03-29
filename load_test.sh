#!/bin/bash

BASE_URL="${BASE_URL:-http://localhost:1489}"
DURATION="${DURATION:-300}"
DELAY="${DELAY:-1}"       

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' 

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}ML Service Load Test${NC}"
echo -e "${BLUE}============================================${NC}"
echo -e "Target: ${BASE_URL}"
echo -e "Duration: ${DURATION} seconds"
echo -e "Delay between cycles: ${DELAY} seconds"
echo -e "${BLUE}============================================${NC}"
echo ""

TOTAL_REQUESTS=0
SUCCESS_REQUESTS=0
ERROR_REQUESTS=0
START_TIME=$(date +%s)

# ============================================
# Шаблон успешного запроса (Class 1 - высокий доход)
# ============================================
PAYLOAD_SUCCESS_1='{
  "age": 45,
  "workclass": "Private",
  "fnlwgt": 150000,
  "education": "Masters",
  "education.num": 14,
  "marital.status": "Married-civ-spouse",
  "occupation": "Exec-managerial",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital.gain": 5000,
  "capital.loss": 0,
  "hours.per.week": 50,
  "native.country": "United-States"
}'

# ============================================
# Шаблон успешного запроса (Class 0 - низкий доход)
# ============================================
PAYLOAD_SUCCESS_0='{
  "age": 22,
  "workclass": "Private",
  "fnlwgt": 80000,
  "education": "High-school",
  "education.num": 9,
  "marital.status": "Never-married",
  "occupation": "Handlers-cleaners",
  "relationship": "Own-child",
  "race": "Black",
  "sex": "Female",
  "capital.gain": 0,
  "capital.loss": 0,
  "hours.per.week": 25,
  "native.country": "Mexico"
}'

# ============================================
# Запрос с пропущенными значениями (для метрики missing_values)
# ============================================
PAYLOAD_MISSING='{
  "age": null,
  "workclass": "Private",
  "fnlwgt": 100000,
  "education": "Bachelors",
  "education.num": 13,
  "marital.status": "Married-civ-spouse",
  "occupation": "Sales",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital.gain": 0,
  "capital.loss": 0,
  "hours.per.week": 40,
  "native.country": "United-States"
}'

# ============================================
# Запрос с ошибкой валидации (неверный тип данных)
# ============================================
PAYLOAD_INVALID='{
  "age": "not_a_number",
  "workclass": "Private",
  "fnlwgt": 100000,
  "education": "Bachelors",
  "education.num": 13,
  "marital.status": "Married-civ-spouse",
  "occupation": "Sales",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital.gain": 0,
  "capital.loss": 0,
  "hours.per.week": 40,
  "native.country": "United-States"
}'

# ============================================
# Запрос с отсутствующим обязательным полем
# ============================================
PAYLOAD_MISSING_FIELD='{
  "workclass": "Private",
  "fnlwgt": 100000,
  "education": "Bachelors",
  "education.num": 13,
  "marital.status": "Married-civ-spouse",
  "occupation": "Sales",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital.gain": 0,
  "capital.loss": 0,
  "hours.per.week": 40,
  "native.country": "United-States"
}'


send_request() {
    local payload="$1"
    local description="$2"
    
    RESPONSE=$(curl -s -w "\n%{http_code}" -X POST "${BASE_URL}/predict" \
        -H "Content-Type: application/json" \
        -d "$payload")
    
    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | head -n-1)
    
    TOTAL_REQUESTS=$((TOTAL_REQUESTS + 1))
    
    if [[ "$HTTP_CODE" == "200" ]]; then
        SUCCESS_REQUESTS=$((SUCCESS_REQUESTS + 1))
        echo -e "${GREEN}✓${NC} [$description] HTTP $HTTP_CODE"
        
        PREDICTION=$(echo "$BODY" | grep -o '"prediction":[0-9]' | cut -d':' -f2)
        if [[ -n "$PREDICTION" ]]; then
            echo -e "   └─ Prediction: Class $PREDICTION"
        fi
    else
        ERROR_REQUESTS=$((ERROR_REQUESTS + 1))
        echo -e "${RED}✗${NC} [$description] HTTP $HTTP_CODE"
    fi
}

# ============================================
# Функция health check
# ============================================
health_check() {
    RESPONSE=$(curl -s -w "\n%{http_code}" -X GET "${BASE_URL}/health")
    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    
    if [[ "$HTTP_CODE" == "200" ]]; then
        echo -e "${GREEN}✓${NC} [Health Check] HTTP $HTTP_CODE"
    else
        echo -e "${RED}✗${NC} [Health Check] HTTP $HTTP_CODE"
    fi
}

# ============================================
# Функция обновления модели (опционально)
# ============================================
update_model() {
    local run_id="${1:-your-run-id-here}"
    
    RESPONSE=$(curl -s -w "\n%{http_code}" -X POST "${BASE_URL}/updateModel" \
        -H "Content-Type: application/json" \
        -d "{\"run_id\": \"$run_id\"}")
    
    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    
    if [[ "$HTTP_CODE" == "200" ]]; then
        echo -e "${GREEN}✓${NC} [Model Update] HTTP $HTTP_CODE (run_id: $run_id)"
    else
        echo -e "${YELLOW}⚠${NC} [Model Update] HTTP $HTTP_CODE (ожидаемо для тестирования)"
    fi
}

# ============================================
# Основной цикл
# ============================================
echo -e "${YELLOW} Starting load test...${NC}"
echo ""

while true; do
    CURRENT_TIME=$(date +%s)
    ELAPSED=$((CURRENT_TIME - START_TIME))
    
    if [[ $ELAPSED -ge $DURATION ]]; then
        echo ""
        echo -e "${BLUE}============================================${NC}"
        echo -e "${GREEN} Load test completed!${NC}"
        echo -e "${BLUE}============================================${NC}"
        break
    fi
    
    CYCLE=$((ELAPSED / DELAY + 1))
    echo -e "${BLUE}--- Cycle $CYCLE (${ELAPSED}s elapsed) ---${NC}"
    
    for i in {1..3}; do
        send_request "$PAYLOAD_SUCCESS_1" "Success-Class1-$i"
        sleep 0.2
    done
    
    for i in {1..2}; do
        send_request "$PAYLOAD_SUCCESS_0" "Success-Class0-$i"
        sleep 0.2
    done
    
    send_request "$PAYLOAD_MISSING" "Missing-Values"
    sleep 0.2
    
    send_request "$PAYLOAD_INVALID" "Invalid-Type"
    sleep 0.2
    
    send_request "$PAYLOAD_MISSING_FIELD" "Missing-Field"
    sleep 0.2
    
    health_check
    sleep 0.2
    
    if [[ $((ELAPSED % 30)) -eq 0 ]] && [[ $ELAPSED -gt 0 ]]; then
        echo -e "${YELLOW} Attempting model update...${NC}"
        update_model "test-run-id-${CYCLE}"
        sleep 0.5
    fi
    
    echo ""
    echo -e "Stats so far: ${GREEN}Success: $SUCCESS_REQUESTS${NC} | ${RED}Errors: $ERROR_REQUESTS${NC} | Total: $TOTAL_REQUESTS"
    echo ""
    
    sleep $DELAY
done

# ============================================
# Итоговая статистика
# ============================================
echo ""
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}📈 FINAL STATISTICS${NC}"
echo -e "${BLUE}============================================${NC}"
echo -e "Total Requests:    $TOTAL_REQUESTS"
echo -e "Successful:        ${GREEN}$SUCCESS_REQUESTS${NC}"
echo -e "Errors:            ${RED}$ERROR_REQUESTS${NC}"
if [[ $TOTAL_REQUESTS -gt 0 ]]; then
    ERROR_RATE=$((ERROR_REQUESTS * 100 / TOTAL_REQUESTS))
    echo -e "Error Rate:        ${RED}${ERROR_RATE}%${NC}"
fi
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Check metrics at: ${BASE_URL}/metrics"
echo -e "Check Grafana at: http://158.160.2.37:3000"
echo ""