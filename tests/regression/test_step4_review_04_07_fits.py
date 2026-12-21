"""Step 4 review 4/7. Cancellation, shared model iteration and dispatcher failures."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_a11_fit_queue import _burst

from intan_realtime_sorter.sorting.online_models import (
    FitProgress,
    OnlineGMMSorter,
    OnlineGMMSpatialSorter,
    _RollingModel,
)


def test_cancelled_initial_fit_does_not_turn_next_request_into_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A threshold cut keeps the model object but invalidates the old initial fit."""
    started, release = threading.Event(), threading.Event()
    original = _RollingModel._fit_snapshot

    def hold(self: _RollingModel, *args: object) -> dict | None:
        started.set()
        release.wait(3)
        return original(self, *args)

    monkeypatch.setattr(_RollingModel, "_fit_snapshot", hold)
    sorter = OnlineGMMSorter(max_units=1)
    try:
        sorter.process_block(_burst(0, 20, 1))
        assert started.wait(1)
        sorter.cancel_fits()
        sorter.process_block(_burst(2560, 120, 1))
    finally:
        release.set()
        sorter.close()
    assert sorter.is_calibrated
    assert sorter.fit_progress() == FitProgress(1, 1, 0, 0, 0, 0)


@pytest.mark.parametrize("sorter_type", [OnlineGMMSorter, OnlineGMMSpatialSorter])
def test_calibration_read_during_reset(
    sorter_type: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pause a reader inside the ready check while the acquisition thread resets."""
    sorter = sorter_type(max_units=1)
    sorter.process_block(_burst(0, 3, 1))
    entered, release = threading.Event(), threading.Event()
    ready = _RollingModel.ready.fget

    def pause(self: _RollingModel) -> bool:
        entered.set()
        release.wait(3)
        return ready(self)

    monkeypatch.setattr(_RollingModel, "ready", property(pause))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            reading = pool.submit(lambda: sorter.is_calibrated)
            try:
                assert entered.wait(1)
                sorter.reset()
            finally:
                release.set()
            assert not reading.result(timeout=1)
        assert not sorter.is_calibrated
    finally:
        sorter.close()


@pytest.mark.parametrize("stage", ["_next_fit", "take_fit"])
def test_dispatch_recovers_after_exception(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A single dispatch or snapshot failure cannot strand all subsequent fits."""
    sorter = OnlineGMMSorter(max_units=1)
    target = OnlineGMMSorter if stage == "_next_fit" else _RollingModel
    original = getattr(target, stage)
    failed = threading.Event()

    def fail_once(self: object) -> object:
        if not failed.is_set():
            failed.set()
            if stage == "take_fit":
                original(self)
            raise RuntimeError("模拟取任务失败")
        return original(self)

    monkeypatch.setattr(target, stage, fail_once)
    try:
        sorter.process_block(_burst(0, 16, 1))
        assert failed.wait(1)
        sorter._executor.submit(lambda: None).result(timeout=2)
        sorter.process_block(_burst(2048, 120, 1))
    finally:
        sorter.close()
    assert sorter.is_calibrated
    progress = sorter.fit_progress()
    assert progress.pending == 0
    assert progress.initial_done >= 1
    assert progress.initial_done + progress.refit_done + progress.failed == (
        progress.initial_total + progress.refit_total
    )
