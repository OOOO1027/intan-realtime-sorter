"""Step 5 review. Exercise the actual display, controls and synthetic RHX streams."""

import threading
from pathlib import Path

import numpy as np
import pytest
from test_a03_batch import _ManualSource
from test_b01_b25_ui import MainWindow, _block, _display, _peak
from test_b07_replay import _recording
from test_rhx_client import _make_client, _running_client, _wait_until
from test_rhx_nonamp_outputs import _MixedRHX

from devtools.replay_source import RHDReplaySource
from intan_realtime_sorter.core.types import AcquisitionMetadata, SpikeEvent
from intan_realtime_sorter.ui.state import MAX_DETAIL_SNIPPETS

pytestmark = pytest.mark.usefixtures("qapp")
pytest_plugins = ("test_b01_b25_ui",)


def test_r1_hover_after_shrinking_array(window: MainWindow) -> None:
    """An old pointer position must not index a smaller set of electrodes."""
    h = window.heatmap_panel
    h._on_channel_hovered(31)
    h.set_channels_metadata(window.state.channels[:2])
    h.update_heatmap(np.zeros(2), [0])
    h._on_channel_hovered(31)
    assert h._canvas._hover == -1 and "A-000" in h._hover_label.text()


def test_r1_rank_before_metadata_arrives(window: MainWindow) -> None:
    """An in-flight callback must not look up new names in the previous map."""
    h = window.heatmap_panel
    h.set_channels_metadata(window.state.channels[:2])
    h.update_heatmap(np.zeros(32), [30], ranking=[30])
    assert "A-030" not in h.rank_label.text()
    h.set_channels_metadata(window.state.channels)
    h.update_heatmap(np.zeros(32), [30], ranking=[30])
    assert "A-030" in h.rank_label.text()


def test_r1_metadata_and_cut_are_paired(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shrink the source just after capturing a real high-numbered result."""
    w = window
    w.state.record_trace_blocks([_block([30])])
    read = w.state.display_epoch

    def change_source() -> object:
        epoch = read()
        w.state.set_metadata(AcquisitionMetadata(30000, 2))
        return epoch

    monkeypatch.setattr(w.state, "display_epoch", change_source)
    w._refresh_rate_summary()
    assert w.state.get_status_snapshot().total_channels == 2
    assert w._epoch is None or len(w._rates) == len(w._epoch.channels) == 32
    monkeypatch.undo()
    w.heatmap_panel.set_channels_metadata(w.state.channels)
    w._refresh_rate_summary()
    assert len(w._rates) == 2 and w._epoch is None


def test_r2_quiet_segment_drops_preceding_group(window: MainWindow) -> None:
    """A quiet epoch following a single-channel edit cannot inherit group panes."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(70, uid=4)], [], None, {})
    w._open_snaps(0)
    _display(w)
    assert 4 in w.snaps_panel.snap_headers
    w.snaps_panel.plus_btn.click()
    _display(w)
    assert not w.snaps_panel.snap_headers
    assert w.state.statistics_copy().epochs[0].units[0].unit_id == 4


def test_r3_partial_spike_coverage_uses_array_metric(window: MainWindow) -> None:
    """An uncovered local detection must keep the same missing event rate on both pages."""
    w = window
    w.state.commit_batch(
        [_block([0, 1])],
        [_peak(10, 1)],
        [(0, SpikeEvent(40, 0))],
        None,
        {"spike_channels": (0,)},
    )
    _display(w)
    w._open_snaps(1)
    assert np.isnan(w._rates[1]) and w.spike_panel.rate_source == "事件"
    assert "本段事件 未知" in w.snaps_panel._info_label.text()
    assert "1.00 Hz" in w.snaps_panel.snap_headers[1].text()


@pytest.mark.parametrize("change", [False, True])
def test_r4_read_only_threshold_before_and_after_high(change: bool) -> None:
    """Read the real -80 detector level for a previously unselected HIGH channel."""
    first = 0 if change else 26
    with _running_client(channels_per_port=(32,), pre_enable=((first, "high"),)) as (server, c):
        c.config.layout_poll_interval_s = 0.04
        w = MainWindow(source_factory=lambda _: c)
        try:
            w.auto_threshold_check.setChecked(False)
            w.threshold_spin.setValue(-80)
            assert w.connect_source()
            w._open_snaps(26)
            before = w.snaps_panel.threshold_label.text()
            assert w.start_acquisition()
            if change:
                with server.lock:
                    server.flags[0, "high"] = False
                    server.flags[26, "high"] = True
            assert _wait_until(lambda: w.worker.active_channels == [26], 4)
            assert _wait_until(
                lambda: (
                    bool(w.state.statistics_copy().epochs)
                    and w.state.statistics_copy().epochs[-1].channels[26].effective_samples > 0
                ),
                3,
            )
            _display(w)
            assert w.state.get_channel_threshold(26) == -80
            assert w.state.statistics_copy().epochs[-1].channels[26].threshold_history[0][1] == -80
            assert "跟随 -80.0" in w.snaps_panel.threshold_label.text()
            w.snaps_panel.plus_btn.click()
            assert w.state.get_channel_threshold(26) == -75
            assert "跟随 -80.0" in before
        finally:
            w.close()


def test_r5_connection_has_no_output_readback() -> None:
    """A command connection alone does not prove every HIGH is disabled."""
    with _running_client(channels_per_port=(4,), pre_enable=((2, "high"),)) as (_, c):
        w = MainWindow(source_factory=lambda _: c)
        try:
            assert w.connect_source()
            w._open_snaps(2)
            assert w.worker.read_only_outputs() is None
            assert not w.snaps_panel.output_missing
            assert w.spike_panel.active_channels == [0, 1, 2, 3]
            assert w.start_acquisition()
            assert w.worker.read_only_outputs() == {2}
        finally:
            w.close()


@pytest.mark.parametrize("disconnect", [False, True])
def test_r6_finished_controls_preserve_cut(tmp_path: Path, disconnect: bool) -> None:
    """Click every threshold entry after a natural replay end and after disconnect."""
    source = RHDReplaySource(_recording(tmp_path), speed=0, bandpass=False)
    w = MainWindow(source_factory=lambda _: source)
    try:
        assert w.connect_source()
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        assert w.worker.threshold_overrides
        assert w.start_acquisition()
        assert _wait_until(lambda: not w.worker.is_running, 2)
        if disconnect:
            w.disconnect_source()
        _display(w)
        assert w._epoch.sealed
        p = w.snaps_panel
        buttons = [p.plus_btn, p.minus_btn, p.follow_btn, w.overrides_btn]
        for button in buttons:
            button.click()
        _display(w)
        assert w._epoch and w._epoch.sealed and w._epoch.end_sample == 628
        assert all(not b.isEnabled() for b in buttons)
        if disconnect:
            assert not w.worker.threshold_overrides
    finally:
        w.close()


@pytest.mark.parametrize("split", [False, True])
def test_r7_failed_start_keeps_previous_array(
    window: MainWindow, qapp: object, split: bool
) -> None:
    """A new RHX command socket succeeds and the stream fails because HIGH is off."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(10)], [], None, {})
    w.state.new_epoch("stop")
    w.disconnect_source()
    _display(w)
    old = w.source_label.text()
    with _running_client(channels_per_port=(4,)) as (_, c):
        w._source_factory = lambda _: c
        if split:
            assert w.connect_source()
            assert not w.start_acquisition(silent=True)
        else:
            w._start_connect_task()
            assert _wait_until(lambda: qapp.processEvents() or not w._op_inflight, 4)
        _display(w)
        assert "HIGH" in w.connection_label.toolTip()
        assert w.source_label.text() == old and w.state.get_status_snapshot().total_channels == 32
        assert w._epoch.sealed and len(w._epoch.units) == 1
        assert w.state.statistics_copy().epochs[0].end_sample == 30000
        assert w.state.get_channel_trace_snapshot(0).samples_uv.size


@pytest.mark.parametrize("history", [False, True])
def test_r8_joint_groups_on_non_primary_row(window: MainWindow, history: bool) -> None:
    """Share groups within four channels even after the oldest preview has expired."""
    w = window
    w.state.new_epoch("algorithm", "spatial_pca_gmm")
    detections = [_peak(0, 0, 7), _peak(1, 1, 7), _peak(2, 0)] + [
        _peak(i * 20, 1) for i in range(1, 605)
    ]
    w.state.commit_batch([_block([0, 1])], detections, [], [0] * len(detections), {})
    _display(w)
    assert {u.channel_index for u in w._epoch.units} == {0}
    if history:
        w._open_snaps(1)
        assert set(w.snaps_panel.snap_headers) == {1, 7}
        assert "联合2 峰" in w.snaps_panel.snap_headers[7].text()
        w._open_snaps(4)
        assert not w.snaps_panel.snap_headers
    else:
        row = w.spike_panel._rows[1]
        row.update_from_state(w.state, 1.0, w._epoch)
        assert "2 单元组" in row.header.text() and "605 峰" in row.header.text()


def test_spectral_cut_has_no_voltage_after_last_peak(window: MainWindow) -> None:
    """The lower bound of a full preview may meet the exclusive voltage end."""
    window.state.commit_batch(
        [_block([0], n=128)], [_peak(127)] * MAX_DETAIL_SNIPPETS, [], None, {}
    )
    voltage, ticks = window.state.spectral_window(0)
    assert voltage.size == ticks.size == 0


def test_disabled_output_is_not_offered_for_observation() -> None:
    """An enabled HIGH word may still belong to a disabled amplifier."""
    server = _MixedRHX({"a-aux1"}, {0}).start()
    w = MainWindow(source_factory=lambda _: _make_client(server))
    try:
        assert w.connect_source() and w.start_acquisition()
        _display(w)
        assert w.worker.active_channels == [1, 2]
        w._on_reset_channels_requested()
        assert w.worker.active_channels == [1, 2]
        w._open_snaps(0)
        assert w.snaps_panel.join_btn.isHidden()
        assert "已禁用" in w.snaps_panel._snap_empty_label.text()
        w.heatmap_panel._on_channel_clicked(0, False)
        assert "已禁用" in w.heatmap_panel.filter_hint_label.text()
    finally:
        w.close()
        server.close()


def test_nonamp_mismatch_names_the_actual_output() -> None:
    """Keep the full actionable RHX error on the status label after loss of alignment."""
    server = _MixedRHX({"a-vdd1"}, set())
    server.extra_words_per_frame = 1
    server.start()
    c = _make_client(server)
    c.config.layout_poll_interval_s = 0.04
    w = MainWindow(source_factory=lambda _: c)
    try:
        assert w.connect_source() and w.start_acquisition()
        assert _wait_until(lambda: bool(c.last_error), 4)
        _display(w)
        message = w.connection_label.toolTip()
        assert "Data Output" in message and "关闭A-VDD1" in message
    finally:
        w.close()
        server.close()


def test_live_grades_are_read_off_qt_and_do_not_reappear_after_clear(
    qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow grade cannot block a tick, walk events or replace a newer cut."""
    from intan_realtime_sorter.core.history import HistoryView
    from intan_realtime_sorter.core.statistics import _Trace

    src = _ManualSource()
    w = MainWindow(source_factory=lambda _: src)
    w._ui_timer.stop()
    measure = _Trace.measure
    reader, release = threading.Event(), threading.Event()
    owner = threading.get_ident()
    calls = []

    def hold(trace: _Trace, fs: float) -> tuple:
        calls.append(threading.get_ident())
        reader.set()
        if calls[-1] != owner:
            release.wait(3)
        return measure(trace, fs)

    def no_history(*args: object) -> None:
        raise AssertionError("显示刷新不应读取逐峰表")

    monkeypatch.setattr(HistoryView, "__iter__", no_history)
    try:
        assert w.connect_source() and w.start_acquisition()
        w.state.commit_batch([_block([0])], [_peak(10)], [], None, {})
        monkeypatch.setattr(_Trace, "measure", hold)
        _display(w)
        assert reader.wait(2) and owner not in calls
        w.clear_btn.click()
        release.set()
        _display(w)
        assert w._epoch is None
        w.state.commit_batch([_block([0], 30000)], [_peak(30010, uid=2)], [], None, {})
        assert _wait_until(lambda: qapp.processEvents() or (_display(w) or w._epoch is not None), 3)
        assert [u.unit_id for u in w._epoch.units] == [2]
    finally:
        release.set()
        w.close()


def test_override_waits_for_writable_readback(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused single edit must not write on Qt or change the detector to the request."""
    with _running_client(channels_per_port=(2,)) as (server, client):
        w = MainWindow(source_factory=lambda _: client)
        w.access_combo.setCurrentText("可写")
        try:
            w.auto_threshold_check.setChecked(False)
            assert w.connect_source() and w.start_acquisition()
            assert _wait_until(lambda: not w.worker.controls.is_busy("channels"), 3)
            w._open_snaps(0)
            calls = []
            send = client.set_channel_threshold
            apply = server._apply_set

            def refuse(param: str, value: str) -> None:
                if "threshold" not in param:
                    apply(param, value)

            def record(ch: int, value: float) -> None:
                calls.append(threading.current_thread().name)
                send(ch, value)

            monkeypatch.setattr(server, "_apply_set", refuse)
            monkeypatch.setattr(client, "set_channel_threshold", record)
            w.snaps_panel.plus_btn.click()
            assert _wait_until(lambda: bool(calls), 2)
            assert calls == ["RHXControl"]
            assert _wait_until(lambda: not w.worker.controls.is_busy("override"), 3)
            _display(w)
            assert server.thresholds[0] == w.state.get_channel_threshold(0) == -50
            assert w.snaps_panel.trace_thr_line.value() == -50
        finally:
            w.worker.disconnect()
            w.close()


def test_menu_processes_open_channel_and_odd_harmonics(window: MainWindow) -> None:
    """Measure real masked duration and odd harmonic amplitudes, with and without filters."""
    w = window
    w.worker._pre.classes = w.state.set_signal_metadata({0: (200000, -35), 1: (2e6, -75)}, False)
    w.worker.set_global_threshold(-50)
    mask, notch = w.prep_btn.menu().actions()[:2]
    fs = 30000
    times = np.arange(fs) / fs
    lines = 20 * np.sin(2 * np.pi * 50 * times) + 15 * np.sin(2 * np.pi * 550 * times)
    signal = (lines + np.random.default_rng(2).normal(0, 3, fs)).astype(np.float32)

    def feed(start: int) -> tuple:
        # 连续三次确认，等滤波预热后检验完整一秒。
        for offset in range(0, 5 * fs, fs):
            block = _block([0, 1], start + offset)
            block.samples_uv[:] = signal
            w.worker._ingest([(0, block)], [], w.worker._source, False)
        epoch = w.state.display_epoch()
        voltage, _ = w.state.spectral_window(0)
        assert len(voltage) == fs
        amplitude = 2 * abs(np.fft.rfft(voltage)) / fs
        return epoch.channels[1].effective_samples, amplitude[[50, 550]]

    masked, clean = feed(0)
    mask.trigger()
    notch.trigger()
    valid, raw = feed(5 * fs)
    assert masked == 0 and valid == 5 * fs
    np.testing.assert_allclose(raw, [20, 15], atol=0.15)
    assert np.all(clean < raw * 0.1)
