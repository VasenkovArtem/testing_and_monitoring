from __future__ import annotations

import asyncio
import logging
import os
from collections import deque
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from ml_service.model import Model

logger = logging.getLogger(__name__)

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    from evidently.ui.workspace import RemoteWorkspace

    _EVIDENTLY_AVAILABLE = True
except ImportError:
    _EVIDENTLY_AVAILABLE = False


class DriftBuffer:
    def __init__(self, max_samples: int = 2000) -> None:
        self._max = max_samples
        self._rows: deque[dict[str, Any]] = deque(maxlen=max_samples)

    def add(self, features: dict[str, Any], prediction: int, probability: float) -> None:
        row = dict(features)
        row['prediction'] = int(prediction)
        row['probability'] = float(probability)
        self._rows.append(row)

    def snapshot_dataframe(self) -> pd.DataFrame:
        if not self._rows:
            return pd.DataFrame()
        return pd.DataFrame(list(self._rows))

    def clear(self) -> None:
        self._rows.clear()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


async def evidently_report_loop(_model: Model, buffer: DriftBuffer) -> None:
    if not _EVIDENTLY_AVAILABLE:
        logger.warning('evidently not installed; drift reporting disabled')
        return

    url = os.getenv('EVIDENTLY_URL', '').rstrip('/') + '/'
    project_id = os.getenv('EVIDENTLY_PROJECT_ID', '').strip()
    if not url or url == '/':
        logger.info('EVIDENTLY_URL not set; drift reporting disabled')
        return
    if not project_id:
        logger.info('EVIDENTLY_PROJECT_ID not set; drift reporting disabled')
        return

    interval = _env_int('EVIDENTLY_REPORT_INTERVAL_SEC', 300)
    min_rows = _env_int('EVIDENTLY_MIN_ROWS', 100)
    ref_size = _env_int('EVIDENTLY_REFERENCE_SIZE', 200)

    workspace = RemoteWorkspace(url)

    while True:
        await asyncio.sleep(interval)
        try:
            df = buffer.snapshot_dataframe()
            if len(df) < min_rows:
                continue
            reference_data = df.iloc[:ref_size].copy()
            current_data = df.iloc[ref_size:].copy()
            if len(current_data) < max(30, min_rows // 4):
                continue

            drift_report = Report(metrics=[DataDriftPreset()])
            result = drift_report.run(reference_data=reference_data, current_data=current_data)
            workspace.add_run(project_id, result)
            logger.info(
                'Evidently drift report uploaded (ref=%s cur=%s)',
                len(reference_data),
                len(current_data),
            )
        except Exception:
            logger.exception('Evidently report failed')
