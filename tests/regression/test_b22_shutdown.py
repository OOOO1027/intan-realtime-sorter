"""B-22. Exercise closing while work is in flight, not just an idle viewer."""

import threading
import time

import numpy as np
import pytest

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.online_models import _RollingModel


def test_close_stops_dispatch_before_join(qapp) -> None:
    """Release a delayed poll at shutdown while the worker needs its control lock."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    entered = threading.Event()
    calls = []
    source = MockDataSource(num_channels=1)
    win = MainWindow(source_factory=lambda _: source)

    def delayed(max_blocks: int) -> list[WaveformBlock]:
        """Return a late batch when the window is closing."""
        entered.set()
        win.worker._stop_event.wait(4)
        return [WaveformBlock(0, 30000, np.array([0], np.int32), np.zeros((1, 128), np.float32))]

    source.poll_waveform_blocks = delayed
    try:
        assert win.connect_source()
        process = win.worker._sorter.process_block

        def trace(block: WaveformBlock) -> list:
            """Record any dispatch after the stop signal."""
            calls.append(block)
            return process(block)

        win.worker._sorter.process_block = trace
        assert win.start_acquisition()
        assert entered.wait(3)
        thread = win.worker._thread
    finally:
        win.close()
    assert not thread.is_alive()
    assert not calls


def test_repeated_window_close_waits_for_real_fits(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start real model fits in successive windows and check exceptions and liveness."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    errors = []
    monkeypatch.setattr(threading, "excepthook", errors.append)
    fit = _RollingModel._fit_snapshot
    entered = threading.Event()
    completed = threading.Event()

    def slow_fit(self: _RollingModel, *args) -> dict | None:
        """Widen the shutdown race while still running the actual fit."""
        entered.set()
        time.sleep(0.08)
        try:
            return fit(self, *args)
        finally:
            completed.set()

    monkeypatch.setattr(_RollingModel, "_fit_snapshot", slow_fit)
    for _ in range(6):
        entered.clear()
        completed.clear()
        win = MainWindow(
            source_factory=lambda _: MockDataSource(
                num_channels=1, spike_prob_per_block=1, realtime=True
            )
        )
        try:
            win.show()
            qapp.processEvents()
            assert win.connect_source() and win.start_acquisition()
            thread = win.worker._thread
            assert entered.wait(4)
        finally:
            win.close()
        assert completed.is_set()
        assert not thread.is_alive()
        assert not errors
        win.deleteLater()
        qapp.processEvents()


def test_close_joins_inflight_connect(qapp) -> None:
    """A pending factory must never start acquisition after the window closes."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    entered = threading.Event()
    returned = threading.Event()
    source = MockDataSource(num_channels=1)

    def connect(_: str) -> MockDataSource:
        """Complete connection after close has begun."""
        entered.set()
        time.sleep(0.15)
        returned.set()
        return source

    win = MainWindow(source_factory=connect)
    win._on_acquire_clicked()
    assert entered.wait(2)
    win.close()
    at_close = returned.is_set()
    assert returned.wait(2)
    try:
        assert at_close and not win.worker.is_connected and not win.worker.is_running
    finally:
        win.worker.disconnect()
