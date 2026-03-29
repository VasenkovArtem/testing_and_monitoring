import asyncio

import pandas as pd
import pytest

from ml_service.drift import InMemoryDriftStore, run_drift_monitor_loop


class TestInMemoryDriftStore:
    def test_first_rows_fill_reference_then_current(self):
        store = InMemoryDriftStore(reference_window_size=2, current_window_size=3)

        store.add_observation(pd.DataFrame([{'age': 10}]))
        store.add_observation(pd.DataFrame([{'age': 20}]))
        store.add_observation(pd.DataFrame([{'age': 30}]))

        snapshot = store.snapshot()
        assert list(snapshot.reference_data['age']) == [10, 20]
        assert list(snapshot.current_data['age']) == [30]

    def test_advance_windows_moves_current_to_reference(self):
        store = InMemoryDriftStore(reference_window_size=2, current_window_size=3)
        for age in [10, 20, 30, 40]:
            store.add_observation(pd.DataFrame([{'age': age}]))

        store.advance_windows()
        snapshot = store.snapshot()

        assert list(snapshot.reference_data['age']) == [30, 40]
        assert snapshot.current_data.empty

    def test_reset_clears_all_buffers(self):
        store = InMemoryDriftStore(reference_window_size=2, current_window_size=3)
        for age in [10, 20, 30]:
            store.add_observation(pd.DataFrame([{'age': age}]))

        store.reset()
        snapshot = store.snapshot()

        assert snapshot.reference_data.empty
        assert snapshot.current_data.empty


@pytest.mark.asyncio
async def test_run_drift_monitor_loop_calls_monitor_until_stopped():
    class FakeMonitor:
        def __init__(self):
            self.calls = 0

        def run_once(self):
            self.calls += 1
            return True

    monitor = FakeMonitor()
    stop_event = asyncio.Event()
    task = asyncio.create_task(
        run_drift_monitor_loop(monitor=monitor, interval_seconds=0.01, stop_event=stop_event),
    )

    await asyncio.sleep(0.03)
    stop_event.set()
    await task

    assert monitor.calls >= 2
