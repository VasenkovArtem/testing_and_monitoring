from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

EVIDENTLY_URL = os.getenv("EVIDENTLY_URL", "http://158.160.2.37:8000/")
EVIDENTLY_PROJECT_ID = os.getenv("EVIDENTLY_PROJECT_ID", "")
DRIFT_BATCH_SIZE = int(os.getenv("DRIFT_BATCH_SIZE", "100"))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", "300"))


class DriftMonitor:
    def __init__(self):
        self._data_buffer: List[Dict] = []
        self._reference_data: Optional[pd.DataFrame] = None
        self._lock = threading.Lock()
        self._task: Optional[asyncio.Task] = None

    def collect(self, features_df: pd.DataFrame, prediction: int, probability: float):
        row = features_df.iloc[0].to_dict()
        row["_prediction"] = prediction
        row["_probability"] = probability
        with self._lock:
            self._data_buffer.append(row)

    def start(self):
        if not EVIDENTLY_PROJECT_ID:
            logger.warning("EVIDENTLY_PROJECT_ID not set, drift monitoring disabled")
            return
        try:
            self._task = asyncio.ensure_future(self._run_loop())
        except Exception as e:
            logger.error(f"Failed to start drift monitor: {e}")

    def stop(self):
        if self._task:
            self._task.cancel()

    async def _run_loop(self):
        while True:
            await asyncio.sleep(DRIFT_INTERVAL_SECONDS)
            try:
                self._compute_and_send_report()
            except Exception as e:
                logger.error(f"Drift report failed: {e}")

    def _compute_and_send_report(self):
        with self._lock:
            if len(self._data_buffer) < DRIFT_BATCH_SIZE:
                logger.info(
                    f"Not enough data for drift report: {len(self._data_buffer)}/{DRIFT_BATCH_SIZE}"
                )
                return
            data = list(self._data_buffer)
            self._data_buffer.clear()

        current_data = pd.DataFrame(data)

        pred_cols = ["_prediction", "_probability"]
        feature_cols = [c for c in current_data.columns if c not in pred_cols]

        if self._reference_data is None:
            self._reference_data = current_data.copy()
            logger.info("Set initial reference data for drift monitoring")
            return

        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset
            from evidently.ui.workspace import RemoteWorkspace

            drift_report = Report(metrics=[DataDriftPreset()])
            result = drift_report.run(
                reference_data=self._reference_data[feature_cols],
                current_data=current_data[feature_cols],
            )

            workspace = RemoteWorkspace(EVIDENTLY_URL)
            workspace.add_run(EVIDENTLY_PROJECT_ID, result)
            logger.info("Drift report sent to Evidently")
        except ImportError:
            logger.warning("evidently not installed, skipping drift report")
        except Exception as e:
            logger.error(f"Failed to send drift report: {e}")


drift_monitor = DriftMonitor()
