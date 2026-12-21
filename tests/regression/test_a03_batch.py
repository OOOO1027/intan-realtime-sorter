"""A-03. Pause after detection, before the worker commits the batch."""

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from test_rhx_client import _wait_until

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _block(start: int) -> WaveformBlock:
    x = np.zeros((1, 128), np.float32)
    x[0, 50] = -100
    return WaveformBlock(start, 30000, np.array([0], np.int32), x)


class _ManualSource(MockDataSource):
    """Queue only the supplied synthetic packets, with no background producer."""

    def __init__(self) -> None:
        super().__init__(num_channels=1)
        self.blocks: list[WaveformBlock] = []
        self.events: list[SpikeEvent] = []

    def start_acquisition(self) -> None:
        """Use the test's deterministic schedule."""

    def poll_waveform_blocks(self, max_blocks: int) -> list[WaveformBlock]:
        """Read one entire burst."""
        blocks, self.blocks = self.blocks, []
        return blocks

    def poll_spike_events(self, max_events: int) -> list[SpikeEvent]:
        """Return the scheduled events once."""
        events, self.events = self.events, []
        return events


@pytest.mark.parametrize("action", ["switch", "auto", "clear", "stop"])
def test_control_cannot_split_inflight_batch(action: str) -> None:
    """A control request after peak 50 must still commit 50 and 178 together."""
    worker = AcquisitionWorker(UIStateStore(1))
    source = _ManualSource()
    worker.set_auto_threshold(False)
    source.blocks = [_block(0), _block(128)]
    source.events = [SpikeEvent(50, 0), SpikeEvent(178, 0)]
    worker.connect(source)
    entered, release, changing = threading.Event(), threading.Event(), threading.Event()
    detected = []
    process = worker._sorter.process_block

    def hold(block: WaveformBlock) -> list[SpikeSnippet]:
        """Pause the real detector halfway through the two-block batch."""
        results = process(block)
        detected.extend(s.timestamp for s in results)
        entered.set()
        release.wait(4)
        return results

    def change() -> None:
        """Issue the same control calls as the window."""
        actions: dict[str, Callable] = {
            "switch": lambda: worker.switch_sorter("online_kmeans"),
            "auto": lambda: worker.set_auto_threshold(True),
            "clear": worker.reset_data,
            "stop": worker.stop_acquisition,
        }
        changing.set()
        actions[action]()

    worker._sorter.process_block = hold
    operation = threading.Thread(target=change)
    try:
        worker.start_acquisition()
        assert entered.wait(2)
        operation.start()
        assert changing.wait(1)
        operation.join(0.05)
        release.set()
        operation.join(4)
        assert not operation.is_alive()
        worker.stop_acquisition()
        assert detected == [50, 178]
        assert hasattr(worker.state, "statistics_copy"), "no retained batch after control"
        report = worker.state.statistics_copy()
        first = report.epochs[0]
        assert first.effective_samples == 256
        assert first.input_peaks == 2 and first.discarded_peaks == 0
        for kind in ("local", "rhx"):
            assert [s.timestamp_sample for s in first.events if s.source == kind] == [50, 178]
        assert sum(len(e.events) for e in report.epochs) == 4
        if action != "stop":
            assert first.sealed
    finally:
        release.set()
        worker.disconnect()


def test_failed_batch_reports_skip_and_excludes_exposure() -> None:
    """A failed second block must not turn the first detection into silent loss."""
    worker = AcquisitionWorker(UIStateStore(1))
    source = _ManualSource()
    worker.connect(source)
    process = worker._sorter.process_block

    def fail_second(block: WaveformBlock) -> list[SpikeSnippet]:
        """Raise only after the first peak has been returned."""
        if block.timestamp_start:
            raise ValueError("bad synthetic frame")
        return process(block)

    worker._sorter.process_block = fail_second
    source.blocks = [_block(0), _block(128)]
    try:
        assert hasattr(worker.state, "statistics_copy"), "no separate analysis skip ledger"
        worker.start_acquisition()
        assert _wait_until(lambda: bool(worker.state.get_status_snapshot().last_error))
        worker.stop_acquisition()
        first = worker.state.statistics_copy().epochs[0]
        assert first.input_peaks == first.discarded_peaks == 1
        assert first.effective_samples == 0 and first.skipped_samples == 256
        assert first.skips[0].reason
        assert not first.events
    finally:
        worker.disconnect()


def test_calibration_fits_a_copy_and_switches_after_trigger() -> None:
    """The calibration input is processed once by the previous detector."""
    state = UIStateStore(1)
    worker = AcquisitionWorker(state, "threshold_only", global_threshold_uv=-50)
    source = _ManualSource()
    worker.connect(source)
    original = worker._sorter
    try:
        worker.start_acquisition()
        worker.request_calibration(0.1, 1)
        source.blocks = [_block(0), _block(128)]
        assert _wait_until(lambda: state.get_status_snapshot().is_calibrated, timeout=3)
        assert original is not worker._sorter, "fitting mutated the live detector"
        source.blocks = [_block(256)]
        assert _wait_until(lambda: state.get_channel_trace_snapshot(0).samples_uv.size == 384)
        worker.stop_acquisition()
        a, b = state.statistics_copy().epochs
        assert [[s.timestamp_sample for s in e.events] for e in (a, b)] == [[50, 178], [306]]
        assert a.end_sample == b.start_sample == 256
    finally:
        worker.disconnect()


def test_threshold_transfer_and_manual_reset() -> None:
    """Preserve applied per-channel thresholds across model replacement."""
    worker = AcquisitionWorker(UIStateStore(1))
    source = _ManualSource()
    try:
        worker.connect(source)
        worker.set_global_threshold(-63)
        worker.set_auto_threshold(True)
        worker.start_acquisition()
        # 一秒实测 MAD 为 2.698 µV，噪声为 4 µV，自动判定线为 −18 µV。
        voltage = np.tile(np.array([-2.698, 2.698], np.float32), (1, 15000))
        source.blocks = [WaveformBlock(0, 30000, np.array([0], np.int32), voltage)]
        assert _wait_until(lambda: bool(worker.auto_threshold_values), timeout=3)
        assert worker.auto_threshold_values[0] == pytest.approx(-18)
        model = worker.switch_sorter("online_kmeans")
        x = _block(30000)
        x.samples_uv[0, 50] = -28
        assert [s.timestamp for s in model.process_block(x)] == [30050]
        worker.reset_data()
        assert worker.state.get_channel_threshold(0) == -63
        assert worker.auto_threshold_values == {}
    finally:
        worker.disconnect()


@pytest.mark.parametrize("action", ["switch", "auto", "clear"])
def test_new_segment_can_use_real_pretrigger_samples(action: str) -> None:
    """A trough at new sample 5 has a full waveform across an adjacent cut."""
    source = _ManualSource()
    worker = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-50)
    first, second = _block(0), _block(128)
    first.samples_uv[0, 127] = 3
    second.samples_uv[0, 50] = 0
    second.samples_uv[0, 5] = -100
    worker.connect(source)
    source.blocks = [first]
    try:
        worker.start_acquisition()
        assert _wait_until(
            lambda: worker.state.get_channel_trace_snapshot(0).samples_uv.size == 128
        )
        if action == "switch":
            worker.switch_sorter("online_gmm")
        elif action == "clear":
            worker.reset_data()
        else:
            worker.set_auto_threshold(True)
        source.blocks = [second]
        assert _wait_until(
            lambda: (
                worker.state.get_channel_trace_snapshot(0).samples_uv.size
                == (128 if action == "clear" else 256)
            )
        )
        worker.stop_acquisition()
        assert hasattr(worker.state, "statistics_copy"), "no segments for the boundary peaks"
        a, b = worker.state.statistics_copy().epochs
        assert [r.timestamp_sample for r in a.events] == [50]
        assert b.start_sample == 128
        if action == "auto":
            assert not b.events and b.effective_samples == 0
            assert [(r.timestamp_sample, r.reason) for r in b.discards] == [
                (133, "明确放弃（预热）")
            ]
        else:
            assert [r.timestamp_sample for r in b.events] == [133]
            assert b.effective_samples == 128
    finally:
        worker.disconnect()


def test_failed_batch_export_includes_channel_and_batch_count(tmp_path: Path) -> None:
    """Even a whole rejected batch has an input scope and one rejection reason."""
    import json

    assert hasattr(UIStateStore, "commit_batch"), "no skip record for exported batches"
    from intan_realtime_sorter.core.export import describe_export, export_session_bundle

    state = UIStateStore(1)
    wave = _block(0).samples_uv[0, 30:90]
    state.commit_batch(
        [_block(0), _block(128)], [SpikeSnippet(50, 0, wave)], [], None, {}, "bad frame"
    )
    cut = state.statistics_copy()
    assert "A-000" in describe_export(cut)
    path = export_session_bundle(tmp_path, cut)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["session"]["skipped_batches"] == 1
    assert manifest["session"]["discarded_peaks"] == 1
    assert manifest["session"]["effective_samples"] == 0
    assert manifest["epochs"][0]["channels"] == ["A-000"]
    assert manifest["epochs"][0]["skipped_samples"] == 256
    assert "bad frame" in (path / "skips.csv").read_text(encoding="utf-8-sig")


def test_reset_does_not_drain_unread_source_data() -> None:
    """Clearing the screen is not a second consumer of pending packets."""
    worker = AcquisitionWorker(UIStateStore(1), global_threshold_uv=-50)
    source = _ManualSource()
    worker.connect(source)
    try:
        source.blocks = [_block(0), _block(128)]
        source.events = [SpikeEvent(50, 0)]
        worker.reset_data()
        worker.start_acquisition()
        assert _wait_until(
            lambda: worker.state.get_channel_trace_snapshot(0).samples_uv.size == 256,
            timeout=1,
        )
        worker.stop_acquisition()
        (first,) = worker.state.statistics_copy().epochs
        assert [(r.source, r.timestamp_sample) for r in first.events] == [
            ("local", 50),
            ("local", 178),
            ("rhx", 50),
        ]
    finally:
        worker.disconnect()


@pytest.mark.parametrize("action", ["switch", "auto", "clear"])
def test_switch_matches_continuous_troughs_across_cut(action: str) -> None:
    """Use the next real packet for a complete trough, never expose its samples twice."""
    source = _ManualSource()
    worker = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-50)
    a, b = _block(0), _block(128)
    a.samples_uv[0, 105] = -100
    b.samples_uv[0, 4] = -120
    ready, release = threading.Event(), threading.Event()
    packets = iter(([a], [b]))
    process = worker._sorter.process_block

    def poll(max_blocks: int) -> list[WaveformBlock]:
        """Preserve two distinct dispatches, with real samples already available."""
        return next(packets, [])

    def hold(block: WaveformBlock) -> list[SpikeSnippet]:
        """Issue a command while the first batch is still being processed."""
        out = process(block)
        if block.timestamp_start == 0:
            ready.set()
            release.wait(2)
        return out

    source.poll_waveform_blocks = poll
    worker._sorter.process_block = hold
    worker.connect(source)
    try:
        worker.start_acquisition()
        assert ready.wait(1)
        timer = threading.Timer(0.05, release.set)
        timer.start()
        if action == "switch":
            worker.switch_sorter("pca_gmm_online")
        elif action == "auto":
            worker.set_auto_threshold(True)
        else:
            worker.reset_data()
        timer.join()
        assert _wait_until(
            lambda: (
                worker.state.get_channel_trace_snapshot(0).samples_uv.size
                == (128 if action == "clear" else 256)
            ),
            timeout=2,
        )
        worker.stop_acquisition()
        assert hasattr(worker.state, "statistics_copy")
        first, second = worker.state.statistics_copy().epochs
        assert first.end_sample == second.start_sample == 128
        assert [r.timestamp_sample for r in first.events] == [50, 105]
        if action == "auto":
            assert not second.events and second.effective_samples == 0
            assert first.effective_samples == 128
            assert [(r.timestamp_sample, r.reason) for r in second.discards] == [
                (178, "明确放弃（预热）")
            ]
        else:
            assert [r.timestamp_sample for r in second.events] == [178]
            assert first.effective_samples + second.effective_samples == 256
    finally:
        release.set()
        worker.disconnect()


def test_discontinuous_block_clears_carried_segment_start() -> None:
    """Reusing the detector after a cut must not suppress peaks on an earlier clock."""
    from intan_realtime_sorter.sorting import create_sorter
    from intan_realtime_sorter.sorting.online_sorter import begin_segment, detection_context

    model = create_sorter("threshold_only")
    model.configure(30000, -50)
    assert [s.timestamp for s in model.process_block(_block(2048))] == [2098]
    begin_segment(model, detection_context(model))
    assert [s.timestamp for s in model.process_block(_block(0))] == [50]
    assert [s.timestamp for s in model.process_block(_block(128))] == [178]
