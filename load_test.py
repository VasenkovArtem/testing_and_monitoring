import random
import sys
import threading
import urllib.request
import json

URL = "http://localhost:8890/predict"
TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PARALLEL = int(sys.argv[2]) if len(sys.argv) > 2 else 10

WORKCLASSES = ["State-gov", "Self-emp-not-inc", "Private", "Federal-gov", "Local-gov"]
EDUCATIONS = ["Bachelors", "Some-college", "11th", "HS-grad", "Masters", "Doctorate"]
MARITAL = ["Never-married", "Married-civ-spouse", "Divorced", "Separated", "Widowed"]
OCCUPATIONS = ["Adm-clerical", "Exec-managerial", "Prof-specialty", "Sales", "Tech-support"]
RELATIONSHIPS = ["Not-in-family", "Husband", "Wife", "Own-child", "Unmarried"]
RACES = ["White", "Black", "Asian-Pac-Islander", "Other"]
COUNTRIES = ["United-States", "Cuba", "Jamaica", "India", "Mexico", "Germany"]

def send_request():
    payload = {
        "age": random.randint(18, 78),
        "workclass": random.choice(WORKCLASSES),
        "fnlwgt": random.randint(50000, 800000),
        "education": random.choice(EDUCATIONS),
        "education.num": random.randint(4, 16),
        "marital.status": random.choice(MARITAL),
        "occupation": random.choice(OCCUPATIONS),
        "relationship": random.choice(RELATIONSHIPS),
        "race": random.choice(RACES),
        "sex": random.choice(["Male", "Female"]),
        "capital.gain": random.randint(0, 10000),
        "capital.loss": random.randint(0, 3000),
        "hours.per.week": random.randint(20, 60),
        "native.country": random.choice(COUNTRIES),
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except Exception as e:
        return str(e)

counter = {"done": 0, "lock": threading.Lock()}

def worker():
    result = send_request()
    with counter["lock"]:
        counter["done"] += 1
        done = counter["done"]
    if done % 50 == 0:
        print(f"  {done}/{TOTAL}")

print(f"Отправляем {TOTAL} запросов")

threads = []
for _ in range(TOTAL):
    while threading.active_count() - 1 >= PARALLEL:
        pass
    t = threading.Thread(target=worker)
    t.start()
    threads.append(t)

for t in threads:
    t.join()

print(f"Готово! Отправлено {TOTAL} запросов.")
