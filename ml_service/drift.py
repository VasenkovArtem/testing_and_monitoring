from __future__ import annotations

import asyncio
import copy
import logging
import threading
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import RemoteWorkspace

from ml_service.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

reference_data: list[dict[str, Any]] = [
    {
        'age': 39.0,
        'workclass': 'State-gov',
        'fnlwgt': 77516.0,
        'education': 'Bachelors',
        'education.num': 13.0,
        'marital.status': 'Never-married',
        'occupation': 'Adm-clerical',
        'relationship': 'Not-in-family',
        'race': 'White',
        'sex': 'Male',
        'capital.gain': 2174.0,
        'capital.loss': 0.0,
        'hours.per.week': 40.0,
        'native.country': 'United-States',
    },
    {
        'age': 50.0,
        'workclass': 'Self-emp-not-inc',
        'fnlwgt': 83311.0,
        'education': 'Bachelors',
        'education.num': 13.0,
        'marital.status': 'Married-civ-spouse',
        'occupation': 'Exec-managerial',
        'relationship': 'Husband',
        'race': 'White',
        'sex': 'Male',
        'capital.gain': 0.0,
        'capital.loss': 0.0,
        'hours.per.week': 13.0,
        'native.country': 'United-States',
    },
    {
        'age': 38.0,
        'workclass': 'Private',
        'fnlwgt': 215646.0,
        'education': 'HS-grad',
        'education.num': 9.0,
        'marital.status': 'Divorced',
        'occupation': 'Handlers-cleaners',
        'relationship': 'Not-in-family',
        'race': 'White',
        'sex': 'Male',
        'capital.gain': 0.0,
        'capital.loss': 0.0,
        'hours.per.week': 40.0,
        'native.country': 'United-States',
    },
    {
        'age': 53.0,
        'workclass': 'Private',
        'fnlwgt': 234721.0,
        'education': '11th',
        'education.num': 7.0,
        'marital.status': 'Married-civ-spouse',
        'occupation': 'Handlers-cleaners',
        'relationship': 'Husband',
        'race': 'Black',
        'sex': 'Male',
        'capital.gain': 0.0,
        'capital.loss': 0.0,
        'hours.per.week': 40.0,
        'native.country': 'United-States',
    },
    {
        'age': 28.0,
        'workclass': 'Private',
        'fnlwgt': 338409.0,
        'education': 'Bachelors',
        'education.num': 13.0,
        'marital.status': 'Married-civ-spouse',
        'occupation': 'Prof-specialty',
        'relationship': 'Wife',
        'race': 'Black',
        'sex': 'Female',
        'capital.gain': 0.0,
        'capital.loss': 0.0,
        'hours.per.week': 40.0,
        'native.country': 'Cuba',
    },
    {
        'age': 37.0,
        'workclass': 'Private',
        'fnlwgt': 284582.0,
        'education': 'Masters',
        'education.num': 14.0,
        'marital.status': 'Married-civ-spouse',
        'occupation': 'Exec-managerial',
        'relationship': 'Wife',
        'race': 'White',
        'sex': 'Female',
        'capital.gain': 0.0,
        'capital.loss': 0.0,
        'hours.per.week': 40.0,
        'native.country': 'United-States',
    },
]

reference_data = [{k: row[k] for k in FEATURE_COLUMNS if k in row} for row in reference_data]

current_data_requests: list[dict[str, Any]] = []

_buffer_lock = threading.Lock()

EVIDENTLY_UI_BASE_URL = 'http://158.160.2.37:8000/'
EVIDENTLY_PROJECT_ID = '019d061f-cc08-7b5e-b932-d792a1f258e2'


def append_predict_row(row: dict[str, Any]) -> None:
    with _buffer_lock:
        current_data_requests.append(copy.deepcopy(row))


def _run_drift_and_upload(curr_df: pd.DataFrame, ref_df: pd.DataFrame) -> None:
    drift_report = Report([DataDriftPreset()])
    result = drift_report.run(curr_df, ref_df)
    workspace = RemoteWorkspace(EVIDENTLY_UI_BASE_URL)
    workspace.add_run(EVIDENTLY_PROJECT_ID, result)


def _process_drift_batch(batch: list[dict[str, Any]]) -> None:
    ref_df = pd.DataFrame(reference_data)
    curr_df = pd.DataFrame(batch)
    common = [c for c in curr_df.columns if c in ref_df.columns]
    if len(common) < 1:
        logger.warning('drift: no overlapping columns between reference and current batch')
        return
    ref_part = ref_df[common].copy()
    curr_part = curr_df[common].copy()
    _run_drift_and_upload(curr_part, ref_part)


async def calculate_drift_cron() -> None:
    while True:
        await asyncio.sleep(60)
        with _buffer_lock:
            if len(current_data_requests) <= 50:
                continue
            batch = list(current_data_requests)
            current_data_requests.clear()
        try:
            await asyncio.to_thread(_process_drift_batch, batch)
        except Exception:
            logger.exception('Evidently drift cron: run or upload failed')


def start_drift_cron() -> None:
    asyncio.ensure_future(calculate_drift_cron())
