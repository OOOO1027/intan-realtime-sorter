"""合成采集会话隔离、校准并发和断流回归。"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
from intan_realtime_sorter.io.mock_source import MockDataSource
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _wait_for(check, timeout=4):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.005)
    assert check()


class _ControlledSource(MockDataSource):
    last_error = None
    exhausted = False
    polls = 0
    refuse_layout = False

    def set_active_waveform_channels(self, channel_indices):
        if self.refuse_layout and list(channel_indices) == [3, 4]:
            raise RuntimeError("设备拒绝新布局")
        super().set_active_waveform_channels(channel_indices)

    def poll_waveform_blocks(self, max_blocks=32):
        self.polls += 1
        return super().poll_waveform_blocks(max_blocks)


def test_reconnect_resets_model_clock_buffers_and_versions():
    state = UIStateStore(num_channels=4)
    worker = AcquisitionWorker(state)
    source = MockDataSource(num_channels=4, spike_prob_per_block=0.8, realtime=False)
    try:
        worker.connect(source)
        worker.start_acquisition()
        worker.request_calibration(0.18, 12)
        _wait_for(lambda: state.get_status_snapshot().is_calibrated)
        worker.stop_acquisition()
        state.set_focused_channel(3)
        state.record_focused_trace(
            WaveformBlock(
                0, 30000, np.arange(4, dtype=np.int32), np.ones((4, 128), dtype=np.float32)
            )
        )
        state.record_spike_events([SpikeEvent(999999, 0)])
        state.record_snippets([SpikeSnippet(999999, 0, np.ones(60, dtype=np.float32), 1)])
        state.update_metrics(10, 7)
        state.set_suppressed_artifact_count(40)
        state.set_stream_metrics(4, 3, 5)
        old_version = state.get_channel_snapshot(0).version
        assert state.get_templates_map()
        assert state.get_focused_trace_snapshot().samples_uv.size == 128
        worker.connect(MockDataSource(num_channels=2, sample_rate_hz=20000))
        status = state.get_status_snapshot()
        assert status.connected and not status.running
        assert not status.is_calibrated and not worker._sorter.is_calibrated
        assert state.get_templates_map() == {} and state.get_observed_units_map() == {}
        assert state.get_channel_snapshot(0).raw_waveforms == []
        assert state.get_channel_snapshot(0).version != old_version
        assert state.get_focused_trace_snapshot().samples_uv.size == 0
        assert not state.get_firing_rates().any()
        assert state.focused_channel == 0
        assert state.sample_rate_hz == 20000
        assert worker.active_channels == state.get_active_channels() == [0, 1]
        assert status.total_unit_count == status.suppressed_artifact_count == 0
        assert status.avg_batch_latency_ms == status.dropped_count == status.stream_gaps == 0
        assert status.layout_switches == status.fit_duration_ms == 0
        raster = state.get_raster_snapshot([0, 1], 5.0)
        assert raster.x_seconds.size == 0 and raster.window_end_s == 5.0
    finally:
        worker.disconnect()


def test_failed_channel_switch_does_not_publish_unconfirmed_layout():
    state = UIStateStore(num_channels=6)
    state.set_active_channels([0, 1])
    worker = AcquisitionWorker(state)
    source = _ControlledSource(num_channels=6)
    try:
        worker.connect(source)
        worker.start_acquisition()
        source.refuse_layout = True
        with pytest.raises(RuntimeError, match="拒绝"):
            worker.set_active_channels([3, 4])
        assert source._active_channels == worker.active_channels == state.get_active_channels()
        assert worker.active_channels == [0, 1]
        assert "拒绝" in state.get_status_snapshot().last_error
        assert worker.is_running
        worker.set_active_channels([2, 5])
        assert state.get_active_channels() == [2, 5]
        assert not state.get_status_snapshot().last_error
    finally:
        worker.disconnect()


@pytest.mark.parametrize("change", ["sorter", "source", "channels", "stop", "threshold"])
def test_stale_fit_cannot_block_stream_or_overwrite_new_config(monkeypatch, change):
    state = UIStateStore(num_channels=4)
    worker = AcquisitionWorker(state, "threshold_only")
    source = _ControlledSource(num_channels=4)
    entered, release = threading.Event(), threading.Event()
    cls = type(worker._sorter)
    original = cls.calibrate

    def delayed_fit(self, blocks):
        entered.set()
        assert release.wait(5)
        return original(self, blocks)

    monkeypatch.setattr(cls, "calibrate", delayed_fit)
    try:
        worker.connect(source)
        worker.start_acquisition()
        worker.request_calibration(0.1, 1)
        assert entered.wait(2)
        old_fit = worker._fit_thread
        polls = source.polls
        _wait_for(lambda: source.polls > polls + 3, timeout=1)
        if change == "sorter":
            worker.switch_sorter("pca_gmm_online")
        elif change == "source":
            worker.connect(MockDataSource(num_channels=2, sample_rate_hz=20000))
            worker.start_acquisition()
        elif change == "channels":
            worker.set_active_channels([1, 2])
        elif change == "threshold":
            worker.set_global_threshold(-60)
        else:
            worker.stop_acquisition()
        expected_sorter = worker._sorter
        release.set()
        old_fit.join(timeout=2)
        assert not old_fit.is_alive()
        assert worker._sorter is expected_sorter
        status = state.get_status_snapshot()
        assert not status.is_calibrated and not status.calibrating and not status.last_error
        assert status.running == (change != "stop")
    finally:
        release.set()
        worker.disconnect()


@pytest.mark.parametrize("failure", ["eof", "timeout", "exception"])
def test_worker_stream_fault_stops_and_allows_reconnect(failure):
    state = UIStateStore(4)
    worker = AcquisitionWorker(state)
    source = _ControlledSource(num_channels=4)
    try:
        worker.connect(source)
        worker.start_acquisition()
        worker.request_calibration(duration_s=3)
        if failure == "eof":
            source._connected = False
        elif failure == "timeout":
            source.last_error = "5001 波形超时"
        else:

            def fail_read(max_blocks):
                raise RuntimeError("解包错误")

            source.poll_waveform_blocks = fail_read
        _wait_for(lambda: bool(state.get_status_snapshot().last_error))
        status = state.get_status_snapshot()
        assert not status.calibrating and not status.running and not status.connected
        assert not worker.is_running and not worker.is_connected
        worker.connect(MockDataSource(num_channels=4))
        worker.start_acquisition()
        assert worker.is_running and not state.get_status_snapshot().last_error
    finally:
        worker.disconnect()


def test_regular_end_of_replay_is_not_a_fault():
    state = UIStateStore(4)
    worker = AcquisitionWorker(state)
    source = _ControlledSource(num_channels=4)
    source.exhausted = True
    source.start_acquisition = lambda: None
    try:
        worker.connect(source)
        worker.start_acquisition()
        _wait_for(lambda: not worker.is_running)
        status = state.get_status_snapshot()
        assert status.connected and not status.running and not status.last_error
    finally:
        worker.disconnect()


def test_same_mock_reconnect_is_not_allowed_to_replay_unread_data():
    source = MockDataSource(num_channels=4, waveform_buffer_capacity=1)
    source.connect()
    source._emit_one_block()
    source._emit_one_block()
    assert source.get_dropped_count() > 0
    source.disconnect()
    source.connect()
    try:
        assert source.get_dropped_count() == 0
        assert not source.poll_waveform_blocks()
        assert not source.poll_spike_events()
        source._emit_one_block()
        assert source.poll_waveform_blocks()[0].timestamp_start == 0
    finally:
        source.disconnect()


def test_device_threshold_rounding_is_shared_by_detector_and_source():
    state = UIStateStore(4)
    source = _ControlledSource(num_channels=4)
    source.normalize_threshold_uv = lambda v: float(round(v))
    worker = AcquisitionWorker(state, "threshold_only", -50.6)
    try:
        worker.connect(source)
        assert worker.global_threshold_uv == source._thresholds_uv[0] == -51
        worker.set_global_threshold(-71.7)
        assert worker.global_threshold_uv == source._thresholds_uv[0] == -72
        assert worker._sorter._thresholds_uv[0] == -72
    finally:
        worker.disconnect()


def test_hybrid_single_event_matches_batch_path():
    from intan_realtime_sorter.core.types import UnitTemplate
    from intan_realtime_sorter.io.mock_source import _build_synthetic_templates
    from intan_realtime_sorter.sorting.hybrid_template_sorter import _ChannelTemplateMatcher

    rng = np.random.default_rng(120)
    templates = _build_synthetic_templates(rng)
    matcher = _ChannelTemplateMatcher(0)
    matcher.load_templates([UnitTemplate(0, idx + 1, t) for idx, t in enumerate(templates)])
    snippets = [
        SpikeSnippet(i, 0, t + rng.normal(0, noise, size=60).astype(np.float32))
        for i, (noise, t) in enumerate((n, t) for n in (0, 3, 140) for t in templates)
    ]
    singles = [matcher.match_batch([s])[0] for s in snippets]
    batch = matcher.match_batch(snippets)
    assert [s.unit_id for s in singles] == [s.unit_id for s in batch] == [1, 2, 1, 2, 0, 0]
    for a, b in zip(singles, batch):
        assert a.feature_coords.dtype == np.float32
        np.testing.assert_allclose(a.feature_coords, b.feature_coords, atol=1e-4)


def test_drop_report_separates_waveform_blocks_from_spike_events():
    from intan_realtime_sorter.ui.session_report import session_report

    state = UIStateStore(num_channels=1)
    worker = AcquisitionWorker(state)
    source = MockDataSource(
        num_channels=1, spike_prob_per_block=1.0, spike_buffer_capacity=1,
        waveform_buffer_capacity=2,
    )
    try:
        worker.connect(source)
        for _ in range(5):
            source._emit_one_block()
        assert source.get_drop_counts() == (3, 4)
        assert source.get_dropped_count() == 7
        worker._discarded_blocks = 2
        worker._update_metrics(source, 0.5)
        status = state.get_status_snapshot()
        assert status.dropped_count == 9 and status.dropped_events == 4
        report = session_report(
            status, source="mock", sample_rate_hz=30000, threshold_uv=-50,
            artifact_filter=True, fps=20, grid_size=16, calibration_seconds=2.5, backend=None,
        )
        assert "| 丢弃波形块 | 5 |" in report
        assert "| 丢弃事件 | 4 |" in report
        assert "| 丢弃条目合计 | 9 |" in report
    finally:
        worker.disconnect()


def test_event_queue_drains_before_processing_a_waveform_backlog():
    state = UIStateStore(num_channels=1)
    worker = AcquisitionWorker(state)

    class BurstySource(MockDataSource):
        def start_acquisition(self):
            # 固定 5000 个事件，旧的每批 4096 上限会使首轮仍有积压。
            for i in range(5000):
                self._spike_buffer.push(SpikeEvent(i, 0))

        def poll_waveform_blocks(self, max_blocks=32):
            if not hasattr(self, "first_pending"):
                self.first_pending = self._spike_buffer.size
            self.exhausted = True
            return []

    source = BurstySource(num_channels=1)
    try:
        worker.connect(source)
        worker.start_acquisition()
        _wait_for(lambda: not worker.is_running)
        assert not state.get_status_snapshot().last_error
        assert source.first_pending == 0
    finally:
        worker.disconnect()
