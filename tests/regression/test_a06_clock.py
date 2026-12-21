"""A-06. Events and waveforms must not share a guessed epoch on rewind."""

import struct
from pathlib import Path

import numpy as np
from test_a03_batch import _block, _ManualSource
from test_rhx_client import _wait_until

from intan_realtime_sorter.core.types import SpikeEvent
from intan_realtime_sorter.io.rhx_client import RHXClient, waveform_block_dtype
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_two_identical_intervals_leave_untagged_events_pending() -> None:
    """A pair of identical ticks alone cannot establish packet provenance."""
    source = _ManualSource()
    source.blocks = [_block(0), _block(0)]
    source.events = [SpikeEvent(50, 0), SpikeEvent(50, 0)]
    state = UIStateStore(1)
    worker = AcquisitionWorker(state, global_threshold_uv=-50)
    try:
        worker.connect(source)
        worker.start_acquisition()
        assert _wait_until(lambda: state.get_channel_trace_snapshot(0).samples_uv.size > 0)
        worker.stop_acquisition()
        assert hasattr(state, "statistics_copy"), "no pending event table or clock ID"
        report = state.statistics_copy()
        assert [e.clock_id for e in report.epochs] == [0, 1]
        assert [[s.source for s in e.events] for e in report.epochs] == [["local"], ["local"]]
        assert [s.timestamp_sample for s in report.pending] == [50, 50]
    finally:
        worker.disconnect()


def test_rhx_stamps_at_decode_before_layout_release() -> None:
    """Reading both queues after a reset must preserve their enqueue-time labels."""
    c = RHXClient()
    c._num_channels = 1
    c._active_channels = [0]
    c._band_flags = {0: {"high": True}}
    c._raw_name_to_index = {b"A-000": 0}
    c._rebuild_layout()
    data = np.zeros(1, dtype=waveform_block_dtype(1))
    data["magic"] = 0x2EF07A08
    data["frames"]["timestamp"] = np.arange(128)
    for _ in range(2):
        c._consume_waveform(bytearray(data.tobytes()))
        c._consume_spikes(bytearray(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 50, 1)))
    assert hasattr(c, "poll_clocked_waveforms"), "RHX queue lost the clock at ingress"
    assert [clock for clock, _ in c.poll_clocked_waveforms()] == [0, 1]
    assert [clock for clock, _ in c.poll_clocked_events()] == [0, None]


def test_rewind_does_not_overlay_previous_waveform_or_rate() -> None:
    """The new clock must not show the previous pass's trace and old event rate."""
    source = _ManualSource()
    state = UIStateStore(1)
    worker = AcquisitionWorker(state, global_threshold_uv=-50)
    source.blocks = [_block(0)]
    source.events = [SpikeEvent(50, 0)]
    try:
        worker.connect(source)
        worker.start_acquisition()
        assert _wait_until(lambda: state.get_arrival_rates()[0] > 0, timeout=1)
        source.blocks = [_block(0)]
        assert hasattr(state, "statistics_copy"), "no retained clock history"
        assert _wait_until(lambda: len(state.statistics_copy().epochs) == 2, timeout=1)
        worker.stop_acquisition()
        assert state.get_channel_trace_snapshot(0).samples_uv.size == 128
        assert state.get_arrival_rates()[0] == 0
        first, second = state.statistics_copy().epochs
        assert [s.source for s in first.events] == ["local", "rhx"]
        assert [s.source for s in second.events] == ["local"]
    finally:
        worker.disconnect()


def test_packet_clocks_route_same_ticks_and_quarantine_late_events() -> None:
    """Preserve trustworthy tags even in a mixed poll, without modifying sealed rows."""
    state = UIStateStore(1)
    worker = AcquisitionWorker(state)
    source = _ManualSource()
    worker.connect(source)
    try:
        assert hasattr(worker, "_ingest"), "no clock-aware ingress"
        worker._ingest(
            [(0, _block(0)), (1, _block(0))],
            [(0, SpikeEvent(50, 0, 4)), (1, SpikeEvent(50, 0, 7)), (None, SpikeEvent(50, 0, 2))],
            source,
            False,
        )
        before = state.statistics_copy().epochs[0]
        worker._ingest([], [(0, SpikeEvent(50, 0, 6))], source, False)
        report = state.statistics_copy()
        assert report.epochs[0] == before
        assert [
            [s.unit_or_spike_id for s in e.events if s.source == "rhx"] for e in report.epochs
        ] == [[4], [7]]
        assert [p.spike_id for p in report.pending] == [2, 6]
        assert state.get_arrival_rates()[0] == 0.5
        assert state.get_firing_rates()[0] == 30000 / 128
    finally:
        worker.disconnect()


def test_ambiguous_event_is_explicit_in_window_and_export(qapp, tmp_path: Path) -> None:
    """A visible confirmation count must correspond to labeled pending rows."""
    import csv

    from intan_realtime_sorter.ui.main_window import MainWindow

    window = MainWindow()
    try:
        assert hasattr(window.state, "commit_batch"), "no pending event path"
        from intan_realtime_sorter.core.export import export_session_bundle

        window.state.commit_batch([_block(0)], [], [(None, SpikeEvent(50, 0))], None, {})
        window._on_ui_tick()
        assert "待确认 1" in window.dropped_label.text()
        out = export_session_bundle(tmp_path, window.state.statistics_copy())
        with (out / "pending_events.csv").open(encoding="utf-8-sig") as f:
            (row,) = csv.DictReader(f)
        assert row["status"] == "待确认"
        assert row["timestamp_sample"] == "50" and row["channel_index"] == "0"
        assert row["reason"] and row["clock_id"] == ""
    finally:
        window.close()


def test_late_event_in_first_poll_of_new_clock_reaches_open_epoch() -> None:
    """Route an old tag before sealing, while keeping newer and unknown tags separate."""
    state = UIStateStore(1)
    worker = AcquisitionWorker(state)
    source = _ManualSource()
    worker.connect(source)
    try:
        worker._ingest([(0, _block(0))], [], source, False)
        worker._ingest(
            [(1, _block(0))],
            [(1, SpikeEvent(50, 0, 7)), (None, SpikeEvent(50, 0, 2)), (0, SpikeEvent(50, 0, 4))],
            source,
            False,
        )
        report = state.statistics_copy()
        assert report.epochs[0].sealed
        assert [
            [e.unit_or_spike_id for e in epoch.events if e.source == "rhx"]
            for epoch in report.epochs
        ] == [[4], [7]]
        assert [p.spike_id for p in report.pending] == [2]
        assert state.get_arrival_rates()[0] == 0.5
        assert state.get_firing_rates()[0] == 30000 / 128
        worker._ingest([], [(0, SpikeEvent(50, 0, 5))], source, False)
        after = state.statistics_copy()
        assert after.epochs[0] == report.epochs[0]
        assert [p.spike_id for p in after.pending] == [2, 5]
    finally:
        worker.disconnect()
