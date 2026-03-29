FROM python:3.12-slim

ENV PIP_DEFAULT_TIMEOUT=300
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

ARG PIP_INDEX_URL=https://pypi.org/simple

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install \
    -i "${PIP_INDEX_URL}" \
    --retries 15 \
    --default-timeout=300 \
    -r requirements.txt

WORKDIR /app

COPY . /app

EXPOSE 8890

CMD uvicorn main:app --host 0.0.0.0 --port 8890
