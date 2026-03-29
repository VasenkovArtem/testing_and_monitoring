import asyncio
import logging
import threading
from collections import deque
from dataclasses import dataclass


from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import RemoteWorkspace


import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DriftSnapshot:
    reference_data: pd.DataFrame
    current_data: pd.DataFrame

    @property
    def ready(self) -> bool:
        return not self.reference_data.empty and not self.current_data.empty


class InMemoryDriftStore:
    """
    Thread-safe rolling store for drift checks.

    The first observations fill the reference window, then all subsequent
    observations are collected into the current window.
    """

    def __init__(self, reference_window_size: int, current_window_size: int) -> None:
        self._reference_rows: deque[dict[str, object]] = deque(maxlen=reference_window_size)
        self._current_rows: deque[dict[str, object]] = deque(maxlen=current_window_size)
        self._lock = threading.RLock()

    def add_observation(self, row_df: pd.DataFrame) -> None:
        if row_df.empty:
            return
        row = row_df.iloc[0].to_dict()
        with self._lock:
            if len(self._reference_rows) < self._reference_rows.maxlen:
                self._reference_rows.append(row)
            else:
                self._current_rows.append(row)

    def snapshot(self) -> DriftSnapshot:
        with self._lock:
            reference_data = pd.DataFrame(list(self._reference_rows))
            current_data = pd.DataFrame(list(self._current_rows))
        return DriftSnapshot(reference_data=reference_data, current_data=current_data)

    def advance_windows(self) -> None:
        """
        After a successful report, roll current data into a new reference base.
        """

        with self._lock:
            if not self._current_rows:
                return
            self._reference_rows = deque(
                self._current_rows,
                maxlen=self._reference_rows.maxlen,
            )
            self._current_rows.clear()

    def reset(self) -> None:
        with self._lock:
            self._reference_rows.clear()
            self._current_rows.clear()


class EvidentlyDriftMonitor:
    def __init__(
        self,
        store: InMemoryDriftStore,
        evidently_url: str,
        project_id: str,
        min_dataset_size: int,
    ) -> None:
        self._store = store
        self._project_id = project_id
        self._min_dataset_size = min_dataset_size
        

        self._report_cls = Report
        self._drift_preset_cls = DataDriftPreset
        self._workspace = RemoteWorkspace(evidently_url)

    def run_once(self) -> bool:
        snapshot = self._store.snapshot()
        if not snapshot.ready:
            return False
        if len(snapshot.reference_data) < self._min_dataset_size:
            return False
        if len(snapshot.current_data) < self._min_dataset_size:
            return False

        drift_report = self._report_cls(metrics=[self._drift_preset_cls()])
        result = drift_report.run(
            reference_data=snapshot.reference_data,
            current_data=snapshot.current_data,
        )
        self._workspace.add_run(self._project_id, result)
        self._store.advance_windows()
        return True


async def run_drift_monitor_loop(
    monitor: EvidentlyDriftMonitor,
    interval_seconds: float,
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        try:
            monitor.run_once()
        except Exception:  # noqa: BLE001
            logger.exception('Data drift check failed')
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except TimeoutError:
            continue
