from __future__ import annotations

import asyncio
from collections import deque
from threading import Lock
from typing import Any

import pandas as pd

from ml_service import config
from ml_service.metrics import DRIFT_BUFFER_SIZE, DRIFT_REPORT_TOTAL


class DriftMonitor:
    def __init__(self, max_buffer_size: int) -> None:
        self._buffer: deque[dict[str, object]] = deque(maxlen=max_buffer_size)
        self._lock = Lock()
        self._reference_data: pd.DataFrame | None = None

    def add_record(self, row: dict[str, object]) -> None:
        with self._lock:
            self._buffer.append(row)
            DRIFT_BUFFER_SIZE.set(len(self._buffer))

    def snapshot(self) -> list[dict[str, object]]:
        with self._lock:
            return list(self._buffer)

    def build_report(self, reference_size: int, current_size: int) -> Any | None:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        records = self.snapshot()
        if len(records) < reference_size + current_size:
            return None

        if self._reference_data is None:
            self._reference_data = pd.DataFrame(records[:reference_size])

        current_data = pd.DataFrame(records[-current_size:])
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=self._reference_data, current_data=current_data)
        return report


async def run_drift_job(monitor: DriftMonitor) -> None:
    evidently_url = config.evidently_url()
    project_id = config.evidently_project_id()
    if not evidently_url or not project_id:
        return

    try:
        from evidently.ui.workspace import RemoteWorkspace
    except ModuleNotFoundError:
        return

    workspace = RemoteWorkspace(evidently_url)
    interval = max(10, config.drift_check_interval_seconds())
    reference_size = max(20, config.drift_reference_size())
    current_size = max(20, config.drift_current_size())

    while True:
        try:
            report = monitor.build_report(reference_size=reference_size, current_size=current_size)
            if report is not None:
                workspace.add_run(project_id, report)
                DRIFT_REPORT_TOTAL.labels(status='success').inc()
        except Exception:
            DRIFT_REPORT_TOTAL.labels(status='failure').inc()
        await asyncio.sleep(interval)
