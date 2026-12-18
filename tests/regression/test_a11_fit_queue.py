"""A-11. A paused input must not strand the remaining model fits."""

import threading

import numpy as np
import pytest
from test_rhx_client import _wait_until

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.online_models import OnlineGMMSorter, _RollingModel


def _burst(start: int, peaks: int, channels: int) -> WaveformBlock:
    x = np.random.default_rng(start).normal(0, 4, (channels, peaks * 128)).astype("f")
    x[:, 40::128] -= 120
    return WaveformBlock(start, 30000, np.arange(channels, dtype=np.int32), x)


def test_initial_and_repeat_fits_finish_during_pause() -> None:
    """No empty poll or artificial waveform may be required to keep dispatching."""
    sorter = OnlineGMMSorter(max_units=1)
    try:
        assert len(sorter.process_block(_burst(0, 20, 12))) == 240
        assert _wait_until(lambda: all(m.ready for m in sorter._models.values()), timeout=2)
        assert sorter.fit_progress().initial_done == 12
        sorter.process_block(_burst(2560, 110, 12))
        assert _wait_until(lambda: sorter.fit_progress().refit_done == 12, timeout=3)
        report = sorter.fit_progress()
        assert (report.initial_total, report.refit_total, report.pending) == (12, 12, 0)
    finally:
        sorter.close()


def test_reset_cancels_old_fits_including_inflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """An old fit released after reset cannot publish a label or start stale work."""
    started, release = threading.Event(), threading.Event()
    original = _RollingModel._fit_snapshot
    seen = []

    def hold(self: _RollingModel, *args: object) -> dict | None:
        seen.append(self)
        started.set()
        release.wait(3)
        return original(self, *args)

    monkeypatch.setattr(_RollingModel, "_fit_snapshot", hold)
    sorter = OnlineGMMSorter(max_units=1)
    try:
        sorter.process_block(_burst(0, 20, 8))
        assert started.wait(1)
        for i in range(10):
            sorter.process_block(_burst(2560 + 128 * i, 1, 8))
        old = list(sorter._models.values())
        sorter.reset()
    finally:
        release.set()
        sorter.close()
    assert len(seen) == 1 and not any(m.ready for m in old)


def test_work_queue_is_bounded_without_starving_large_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Limit outstanding jobs while retaining demand on unscheduled channel models."""
    started, release = threading.Event(), threading.Event()
    original = _RollingModel._fit_snapshot

    def hold(self: _RollingModel, *args: object) -> dict | None:
        started.set()
        release.wait(4)
        return original(self, *args)

    monkeypatch.setattr(_RollingModel, "_fit_snapshot", hold)
    sorter = OnlineGMMSorter(max_units=1)
    try:
        sorter.process_block(_burst(0, 16, 80))
        assert started.wait(1)
        for i in range(70):
            sorter.process_block(_burst(2048 + i * 128, 1, 80))
        assert sum(m._inflight for m in sorter._models.values()) <= 8
        release.set()
        assert _wait_until(lambda: all(m.ready for m in sorter._models.values()), timeout=4)
    finally:
        release.set()
        sorter.close()


def test_retry_after_failed_initial_fit_is_still_initial(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pending request can only be a refit after an initial model was published."""
    started, release = threading.Event(), threading.Event()
    original = _RollingModel._fit_snapshot

    def fail_once(self: _RollingModel, *args: object) -> dict | None:
        if not started.is_set():
            started.set()
            release.wait(3)
            return None
        return original(self, *args)

    monkeypatch.setattr(_RollingModel, "_fit_snapshot", fail_once)
    sorter = OnlineGMMSorter(max_units=1)
    try:
        sorter.process_block(_burst(0, 20, 1))
        assert started.wait(1)
        sorter.process_block(_burst(2560, 120, 1))
        release.set()
        assert _wait_until(lambda: sorter.is_calibrated, timeout=2)
        report = sorter.fit_progress()
        assert (report.initial_done, report.initial_total, report.failed) == (1, 2, 1)
        assert report.refit_total == report.pending == 0
    finally:
        release.set()
        sorter.close()
