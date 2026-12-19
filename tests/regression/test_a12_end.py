"""A-12. Complete terminal waveforms and non-blocking calibration."""

import threading

import numpy as np
import pytest
from test_a03_batch import _block, _ManualSource
from test_rhx_client import _wait_until

from intan_realtime_sorter.core.types import UnitTemplate, WaveformBlock
from intan_realtime_sorter.sorting import create_sorter, list_sorters
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


@pytest.mark.parametrize(
    "name", sorted({s["name"] for s in list_sorters(True)} | {"threshold_only"})
)
def test_final_complete_peak_is_emitted_once(name: str) -> None:
    """Peak 79 has all 60 samples even when no next block arrives."""
    model = create_sorter(name)
    model.configure(30000, -50)
    block = _block(0)
    block.samples_uv[:] = 0
    block.samples_uv[0, 79] = -100
    first = model.process_block(block)
    assert [s.timestamp for s in first] == [79]
    np.testing.assert_array_equal(first[0].waveform_uv, block.samples_uv[0, 59:119])
    assert [s.timestamp for s in model.process_block(_block(128))] == [178]


def test_calibration_keeps_polling_and_stop_joins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the actual fitting stage while a second burst arrives."""
    state = UIStateStore(1)
    source = _ManualSource()
    worker = AcquisitionWorker(state)
    entered, release, done = threading.Event(), threading.Event(), threading.Event()

    def hold(self: object, blocks: list[WaveformBlock]) -> list[UnitTemplate]:
        """Make fitting last longer than the old timeout."""
        entered.set()
        release.wait(6)
        done.set()
        return []

    monkeypatch.setattr(type(worker._sorter), "calibrate", hold)
    stop = threading.Thread(target=worker.stop_acquisition)
    try:
        worker.connect(source)
        worker.start_acquisition()
        worker.request_calibration(0.1, 1)
        source.blocks = [_block(0)]
        assert entered.wait(2)
        source.blocks = [_block(128)]
        assert _wait_until(
            lambda: state.get_channel_trace_snapshot(0).samples_uv.size == 256, timeout=0.6
        ), "calibration blocked polling"
        stop.start()
        stop.join(2.1)
        assert stop.is_alive() and worker.is_running
        release.set()
        stop.join(2)
        assert done.is_set() and not stop.is_alive() and not worker.is_running
        assert sum(e.input_peaks for e in state.statistics_copy().epochs) == 2
    finally:
        release.set()
        if stop.ident:
            stop.join(3)
        worker.disconnect()


def test_trough_exactly_at_window_end_and_later_trough() -> None:
    """Do not truncate the search window or re-emit a neighboring channel."""
    model = create_sorter("threshold_only")
    model.configure(30000, -50)
    x = np.zeros((2, 256), np.float32)
    x[:, 87] = -51
    x[0, 88] = -70
    x[1, 90] = -90
    ids = np.arange(2, dtype=np.int32)
    first = model.process_block(WaveformBlock(0, 30000, ids, x[:, :128]))
    assert [(s.channel_index, s.timestamp) for s in first] == [(0, 88)]
    second = model.process_block(WaveformBlock(128, 30000, ids, x[:, 128:]))
    assert [(s.channel_index, s.timestamp) for s in second] == [(1, 90)]


def test_stop_accounts_for_late_poll_without_dispatch() -> None:
    """The close protocol rejects a poll returning after stop and reports its samples."""
    worker = AcquisitionWorker(UIStateStore(1))
    source = _ManualSource()
    entered = threading.Event()

    def poll(max_blocks: int) -> list[WaveformBlock]:
        """Release the poll only after shutdown starts."""
        entered.set()
        assert worker._stop_event.wait(3)
        return [_block(0), _block(128)]

    source.poll_waveform_blocks = poll
    worker.connect(source)
    try:
        worker.start_acquisition()
        assert entered.wait(1)
        worker.stop_acquisition()
        assert hasattr(worker.state, "statistics_copy")
        (first,) = worker.state.statistics_copy().epochs
        assert first.input_peaks == first.discarded_peaks == first.effective_samples == 0
        assert first.skipped_samples == 256 and first.skipped_batches == 1
    finally:
        worker.disconnect()


def test_next_poll_failure_does_not_erase_current_packet() -> None:
    """A failed lookahead must never make an already returned block disappear."""
    worker = AcquisitionWorker(UIStateStore(1), global_threshold_uv=-50)
    source = _ManualSource()
    packets = iter([[_block(0)], None])

    def poll(max_blocks: int) -> list[WaveformBlock]:
        """Fail only the second read."""
        blocks = next(packets, [])
        if blocks is None:
            raise OSError("synthetic stream ended")
        return blocks

    source.poll_waveform_blocks = poll
    try:
        worker.connect(source)
        worker.start_acquisition()
        assert _wait_until(lambda: bool(worker.state.get_status_snapshot().last_error), timeout=2)
        worker.stop_acquisition()
        assert hasattr(worker.state, "statistics_copy")
        assert [
            s.timestamp_sample for e in worker.state.statistics_copy().epochs for s in e.events
        ] == [50]
    finally:
        worker.disconnect()


def test_event_arriving_during_last_read_is_accounted_for() -> None:
    """Shutdown drains the independent decoded event stream even if dispatch has stopped."""
    from intan_realtime_sorter.core.types import SpikeEvent

    worker = AcquisitionWorker(UIStateStore(1))
    source = _ManualSource()
    worker.connect(source)
    pending = threading.Event()
    reading = threading.Event()

    def poll(max_blocks: int) -> list[WaveformBlock]:
        """Supply a last event after the normal event poll."""
        if not pending.is_set():
            pending.set()
            return [_block(0)]
        reading.set()
        worker._stop_event.wait(2)
        source.events = [SpikeEvent(178, 0)]
        return [_block(128)]

    source.poll_waveform_blocks = poll
    try:
        worker.start_acquisition()
        assert pending.wait(1)
        assert reading.wait(1)
        worker.stop_acquisition()
        assert hasattr(worker.state, "statistics_copy")
        cut = worker.state.statistics_copy()
        assert [s.timestamp_sample for e in cut.epochs for s in e.events if s.source == "rhx"] + [
            s.timestamp_sample for s in cut.pending
        ] == [178]
    finally:
        worker.disconnect()
