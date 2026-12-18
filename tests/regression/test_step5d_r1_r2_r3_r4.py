"""Check shared group displays, deferred automatic targets and late RHX receipts."""

import threading
from pathlib import Path

import numpy as np
import pytest
from test_b01_b25_ui import MainWindow, _block, _display, _peak
from test_b07_replay import _recording
from test_rhx_client import _running_client, _wait_until
from test_step4_review_03_05_06_controls import _window
from test_step4c_a1_a2_a4_a6_controls import _lose_reads, _noise_second
from test_step5c_r1_r2_r3 import _receipt

from devtools.replay_source import RHDReplaySource
from intan_realtime_sorter.core.export import export_session_bundle

pytestmark = pytest.mark.usefixtures("qapp")
pytest_plugins = ("test_b01_b25_ui",)


@pytest.mark.parametrize("neighbour_peak", [True, False])
def test_r1_joint_display_and_primary_filter(window: MainWindow, neighbour_peak: bool) -> None:
    """Show both groups on channel 1, but select channel 0 alone."""
    w = window
    w.state.new_epoch("algorithm", "spatial_pca_gmm")
    peaks = [_peak(0, 0, 7), _peak(1, int(neighbour_peak), 7), _peak(2, 0)]
    w.state.commit_batch([_block([0, 1])], peaks, [], [0] * len(peaks), {})
    _display(w)
    assert {u.channel_index for u in w._epoch.units} == {0}
    row = w.spike_panel._rows[1]
    row.update_from_state(w.state, 1.0, w._epoch)
    assert "2 单元组" in row.header.text()
    w._open_snaps(1)
    assert set(w.snaps_panel.snap_headers) == {1, 7}
    h = w.heatmap_panel
    h._on_channel_hovered(1)
    w._open_channel_detail(1)
    assert "2 组" in h._hover_label.text()
    assert "2 组" in h._canvas.badge(1)
    assert "2 组" in w._detail_dialogs[1].summary_label.text()
    h.sorted_only_btn.click()
    assert w.worker.active_channels == [0]


@pytest.mark.parametrize("action", ["multiplier", "reopen", "clear", "calibration", "all"])
def test_r2_independent_target_at_reestimate(action: str) -> None:
    """An independent setting survives re-estimation and follows that second on release."""
    with _window() as (w, server, client):
        worker = w.worker
        if action == "calibration":
            client.poll_clocked_waveforms = lambda max_blocks: []
            client.poll_clocked_events = lambda max_events: []
            assert w.start_acquisition()
        _noise_second(worker, client, 0, 4)
        _receipt(w, "rolling")
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        _receipt(w, "override")
        if action == "all":
            w._open_snaps(1)
            w.snaps_panel.plus_btn.click()
            _receipt(w, "override")
        if action == "reopen":
            w.auto_threshold_check.click()
            _receipt(w, "threshold")
        if action == "calibration":
            worker.request_calibration(duration_s=0.1, min_blocks=1)
        _noise_second(worker, client, 1, 8)
        if action == "calibration":
            assert _wait_until(lambda: not w.state.get_status_snapshot().calibrating, 3)
            _receipt(w, "rolling")
        elif action == "clear":
            w.clear_btn.click()
            _receipt(w, "clear")
        else:
            if action == "reopen":
                w.auto_threshold_check.click()
            else:
                w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
            _receipt(w, "threshold")
        expected = -42 if action in ("multiplier", "all") else -53
        assert server.thresholds == {0: -22, 1: -22 if action == "all" else expected}
        assert w.state.get_channel_threshold(0) == worker.threshold_overrides[0] == -22
        pending = worker.rx_stats()["threshold_unconfirmed"]
        # 后一秒的噪声不应改掉这次预留的目标。
        _noise_second(worker, client, 2, 12)
        if action in ("multiplier", "all"):
            w.overrides_btn.click()
        else:
            w.snaps_panel.follow_btn.click()
        _receipt(w, "override")
        assert server.thresholds == {0: expected, 1: expected}
        assert 0 in pending and not worker.rx_stats()["threshold_unconfirmed"]
        assert not worker.threshold_overrides and worker.auto_threshold_values[0] == expected
        assert w.state.get_channel_threshold(0) == expected
        assert all(m._thresholds_uv[0] == expected for m in worker._models())


def test_r2_no_new_noise_cannot_reuse_an_old_multiplier() -> None:
    """With no valid new estimate, release to the unconfirmed global fallback."""
    with _window() as (w, server, client):
        _noise_second(w.worker, client, 0, 4)
        _receipt(w, "rolling")
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        _receipt(w, "override")
        w.clear_btn.click()
        _receipt(w, "clear")
        w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
        _receipt(w, "threshold")
        w.snaps_panel.follow_btn.click()
        _receipt(w, "override")
        assert server.thresholds[0] == w.state.get_channel_threshold(0) == -50
        assert "A-000 自动阈值未确认" in w.connection_label.toolTip()


@pytest.mark.parametrize("action", ["manual", "partial", "override", "auto"])
def test_r3_stop_during_readback(action: str) -> None:
    """Hold the final write until stop has sealed a cut, then restart this connection."""
    with _window() as (w, server, client):
        worker = w.worker
        client.poll_clocked_waveforms = lambda max_blocks: []
        client.poll_clocked_events = lambda max_events: []
        assert w.start_acquisition()
        w.auto_threshold_check.click()
        _receipt(w, "threshold")
        _noise_second(worker, client, 0, 4)
        if action == "partial":
            _lose_reads(client, {1})
        entered, release = threading.Event(), threading.Event()
        send = client.set_channel_threshold

        def hold(ch: int, value: float) -> None:
            send(ch, value)
            if ch == (0 if action == "override" else 1):
                entered.set()
                assert release.wait(5)

        client.set_channel_threshold = hold
        try:
            if action == "auto":
                w.auto_threshold_check.click()
            elif action == "override":
                w._open_snaps(0)
                w.snaps_panel.minus_btn.click()
            else:
                w.threshold_spin.setValue(-60)
            assert entered.wait(2)
            w.stop_acquisition()
            last = w.state.display_epoch()
            assert last and last.sealed
            revision = w.state.display_revision
        finally:
            release.set()
        _receipt(w, "override" if action == "override" else "threshold")
        assert w.state.display_epoch() is last and w.state.display_revision == revision
        level = {"override": -55, "auto": -27}.get(action, -60)
        assert server.thresholds[0] == level
        assert w.state.get_channel_threshold(0) == level
        assert all(m._thresholds_uv[0] == level for m in worker._models())
        if action == "partial":
            assert server.thresholds[1] == -60 and w.state.get_channel_threshold(1) == -50
            assert "A-001 阈值未确认" in w.connection_label.toolTip()
        elif action == "auto":
            assert worker.auto_threshold_settings == (True, 4.5)
            assert worker.auto_threshold_values == {0: -27, 1: -27}
        elif action == "override":
            assert worker.threshold_overrides == {0: -55}
        else:
            assert worker.global_threshold_uv == w.threshold_spin.value() == -60
        assert w.start_acquisition()
        _noise_second(worker, client, 1, 8)
        assert w.state.display_epoch().channels[0].threshold_history[0][1] == level


def test_r4_eof_preset_keeps_export_and_trace(tmp_path: Path) -> None:
    """An edited preset cannot change the replay detector, waveform or exported evidence."""
    source = RHDReplaySource(_recording(tmp_path), speed=0, bandpass=False)
    w = MainWindow(source_factory=lambda _: source)
    try:
        assert w.connect_source()
        w.auto_threshold_check.click()
        w._open_snaps(0)
        assert w.start_acquisition() and _wait_until(lambda: not w.worker.is_running, 2)
        _display(w)
        last = w._epoch
        before = export_session_bundle(tmp_path / "before", w.state.statistics_copy())
        trace = w.state.get_channel_trace_snapshot(0).samples_uv.copy()
        w.threshold_spin.setValue(-70)
        _display(w)
        after = export_session_bundle(tmp_path / "after", w.state.statistics_copy())
        assert {p.name: p.read_bytes() for p in before.iterdir()} == {
            p.name: p.read_bytes() for p in after.iterdir()
        }
        assert w._epoch is last and last.end_sample == 628 and last.sealed
        assert trace.size and w.snaps_panel.trace_thr_line.value() == -50
        np.testing.assert_array_equal(w.state.get_channel_trace_snapshot(0).samples_uv, trace)
        assert w.threshold_spin.isEnabled() and w.threshold_spin.value() == -70
        assert "下次开始时生效" in w.auto_threshold_label.text()
    finally:
        w.close()


@pytest.mark.parametrize("when", ["disconnected", "connected", "stopped"])
def test_r4_manual_preset_before_first_batch(when: str) -> None:
    """Wait for RHXControl before processing samples, including on the same connection."""
    with _window() as (w, _, first), _running_client(channels_per_port=(2,)) as (other, second):
        client = first if when == "stopped" else second
        assert w.start_acquisition()
        assert _wait_until(lambda: w.state.display_epoch() is not None, 2)
        if when == "stopped":
            w.stop_acquisition()
        else:
            w.disconnect_source()
            w._source_factory = lambda _: second
            if when == "connected":
                assert w.connect_source()
        w._open_snaps(0)
        _display(w)
        last = w._epoch
        calls = []
        send = client.set_channel_threshold

        def record(ch: int, value: float) -> None:
            calls.append((threading.current_thread().name, ch, value))
            send(ch, value)

        client.set_channel_threshold = record
        w.auto_threshold_check.click()
        w.threshold_spin.setValue(-70)
        _display(w)
        assert not calls and w._epoch is last and last.sealed
        assert not w.snaps_panel.plus_btn.isEnabled()
        if when == "disconnected":
            assert w.connect_source()
        assert w.start_acquisition()
        assert _wait_until(lambda: (e := w.state.display_epoch()) and not e.sealed, 2)
        assert client.last_threshold(0) == w.worker.global_threshold_uv == -70
        assert calls == [("RHXControl", 0, -70), ("RHXControl", 1, -70)]
        if when != "stopped":
            assert other.thresholds == {0: -70, 1: -70}
        assert w.state.get_channel_threshold(0) == -70
        assert w.state.display_epoch().channels[0].threshold_history[0][1] == -70


def test_r4_stopped_auto_preset_uses_next_voltage() -> None:
    """Use the selected multiple for the first estimate after resuming, never at rest."""
    with _window() as (w, server, client):
        client.poll_clocked_waveforms = lambda max_blocks: []
        client.poll_clocked_events = lambda max_events: []
        assert w.start_acquisition()
        w.auto_threshold_check.click()
        _receipt(w, "threshold")
        _noise_second(w.worker, client, 0, 4)
        w.stop_acquisition()
        _display(w)
        w.auto_threshold_check.click()
        w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
        _display(w)
        assert w.worker.auto_threshold_settings == (False, 4.5)
        assert server.thresholds == {0: -50, 1: -50} and w.state.display_finished
        assert w.start_acquisition()
        _noise_second(w.worker, client, 1, 8)
        _receipt(w, "rolling")
        assert w.worker.auto_threshold_settings == (True, 3.5)
        assert server.thresholds == w.worker.auto_threshold_values == {0: -42, 1: -42}


def test_r4_preset_invalidates_independent_receipt_before_new_noise() -> None:
    """An override released before new voltage must not use the preceding multiple."""
    with _window() as (w, server, client):
        client.poll_clocked_waveforms = lambda max_blocks: []
        client.poll_clocked_events = lambda max_events: []
        assert w.start_acquisition()
        _noise_second(w.worker, client, 0, 4)
        _receipt(w, "rolling")
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        _receipt(w, "override")
        w.stop_acquisition()
        _display(w)
        w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
        assert server.thresholds == {0: -22, 1: -27}
        assert w.start_acquisition()
        w.state.commit_batch([_block([0, 1], 30000, 128)], [], [], None, {})
        _display(w)
        w.snaps_panel.follow_btn.click()
        _receipt(w, "override")
        assert server.thresholds[0] == w.state.get_channel_threshold(0) == -50
        assert "A-000 自动阈值未确认" in w.connection_label.toolTip()
        _noise_second(w.worker, client, 2, 8)
        _receipt(w, "rolling")
        assert server.thresholds == {0: -42, 1: -42}
        assert not w.worker.rx_stats()["threshold_unconfirmed"]


def test_r1_joint_counts_keep_tiny_cell_markers(window: MainWindow) -> None:
    """A shared count must not erase the state glyph when the label cannot fit."""
    w = window
    w.state.new_epoch("algorithm", "spatial_pca_gmm")
    w.state.commit_batch([_block([0, 1])], [_peak(20)], [], [0], {})
    _display(w)
    canvas = w.heatmap_panel._canvas
    assert "1 组" in canvas.badge(1)
    # 比同一台机器同一格的像素，不绑定操作系统的字体和渲染结果。
    canvas.configure_grid(list(range(1024)), 32, 32)
    canvas.statuses = {0: "无事件", 1: "未观察", 2: "已屏蔽", 3: "已停止计算"}
    assert canvas._cell_rect(0).height() < 15
    rates = np.zeros(1024)
    canvas.set_data(rates, [], {})
    markers = canvas.grab().toImage()
    canvas.set_data(rates, [], dict.fromkeys(range(4), 1))
    shared = canvas.grab().toImage()
    for ch in canvas.statuses:
        rect = canvas._cell_rect(ch).toAlignedRect()
        assert markers.copy(rect) == shared.copy(rect), canvas.statuses[ch]
