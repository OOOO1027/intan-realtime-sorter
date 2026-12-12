"""仅用合成事件检查界面统计口径、时间连续性与抽样覆盖。"""

from __future__ import annotations

import os

import numpy as np
import pytest

from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import MAX_DISPLAY_UNITS, MAX_RASTER_EVENTS, UIStateStore


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    return widgets.QApplication.instance() or widgets.QApplication([])


def _spike(timestamp: int, unit_id: int, ch: int = 0) -> SpikeSnippet:
    return SpikeSnippet(
        timestamp=timestamp,
        channel_index=ch,
        unit_id=unit_id,
        waveform_uv=np.full(60, -80, dtype=np.float32),
    )


def _block(start: int, channel: int = 0) -> WaveformBlock:
    return WaveformBlock(
        timestamp_start=start,
        sample_rate_hz=20000.0,
        channel_indices=np.array([channel], dtype=np.int32),
        samples_uv=np.arange(start, start + 8, dtype=np.float32).reshape(1, -1),
    )


def test_isi_pools_intervals_within_sorted_units_only(qapp) -> None:
    from intan_realtime_sorter.ui.channel_detail_dialog import ChannelDetailDialog

    state = UIStateStore(num_channels=1, sample_rate_hz=30000.0)
    state.record_snippets(
        [_spike(t, 1) for t in [700, 100, 400]]
        + [_spike(t, 2) for t in [136, 436, 736]]
        + [_spike(t, 0) for t in [701, 702]]
    )
    dlg = ChannelDetailDialog(0, state)
    try:
        assert "0.00%（4 个间隔）" in dlg.isi_stats_label.text()
        hist = dlg.isi_bars.opts["height"]
        assert hist[10] == hist.sum() == 4

        # 加入一个违规间隔及一个超出直方图范围的长间隔，仍按全部间隔加权。
        state.record_snippets([_spike(730, 1), _spike(4000, 1)])
        dlg.refresh()
        assert "16.67%（6 个间隔）" in dlg.isi_stats_label.text()
        assert dlg.isi_bars.opts["height"].sum() == 5
        dlg.unit_combo.setCurrentIndex(dlg.unit_combo.findData(1))
        assert "25.00%（4 个间隔）" in dlg.isi_stats_label.text()
        dlg.unit_combo.setCurrentIndex(dlg.unit_combo.findData(0))
        assert "未分选，仅显示触发间隔" in dlg.isi_stats_label.text()
        assert dlg.isi_bars.opts["height"].sum() == 1
    finally:
        dlg.close()


def test_raster_downsamples_entire_window_preserving_rare_rows_and_count(qapp) -> None:
    from intan_realtime_sorter.ui.raster_panel import JointRasterPanel

    state = UIStateStore(num_channels=2, sample_rate_hz=20000.0)
    state.record_snippets([_spike(i * 14, 1 + i % 2) for i in range(7000)])
    state.record_snippets([_spike(125, 3), _spike(126, 0), _spike(127, 1, ch=1)])
    snap = state.get_raster_snapshot([0], 5.0, include_unsorted=False)
    assert snap.event_count == 7001
    assert not snap.history_truncated
    assert snap.x_seconds.size == 2400
    assert snap.x_seconds[0] == 0.0
    assert snap.x_seconds[-1] == 6999 * 14 / 20000
    assert set(snap.point_unit_ids) == {1, 2, 3}
    assert np.count_nonzero(snap.point_unit_ids == 3) == 1
    assert np.all(np.diff(snap.x_seconds) >= 0.0)
    assert state.get_raster_snapshot([0], max_points=1).x_seconds.size == 1

    panel = JointRasterPanel()
    try:
        panel.window_combo.setCurrentIndex(panel.window_combo.findData(5.0))
        panel.refresh_from_state(state, [0])
        assert "窗口内脉冲: 7002（抽样显示 2400）" in panel._info_label.text()
        state.record_focused_trace(_block(200000))
        panel.refresh_from_state(state, [0])
        assert "窗口内脉冲: 0" in panel._info_label.text()
        assert not any(panel._bucket_has_data.values())
    finally:
        panel.close()


def test_raster_reports_overwritten_history_only_inside_window() -> None:
    state = UIStateStore(num_channels=1, sample_rate_hz=20000.0)
    state.record_snippets([_spike(i, 1) for i in range(MAX_RASTER_EVENTS + 1)])
    snap = state.get_raster_snapshot([0], 5.0)
    assert snap.history_truncated
    assert snap.event_count == MAX_RASTER_EVENTS
    assert not state.get_raster_snapshot([0], 0.1).history_truncated


def test_snaps_trace_resets_after_gap_or_missing_channel() -> None:
    state = UIStateStore(num_channels=2, sample_rate_hz=20000.0)
    state.record_focused_trace_blocks([_block(0), _block(8)])
    np.testing.assert_array_equal(state.get_focused_trace_snapshot().samples_uv, np.arange(16))
    state.record_focused_trace_blocks([_block(24), _block(32)])
    np.testing.assert_array_equal(state.get_focused_trace_snapshot().samples_uv, np.arange(24, 40))
    state.record_focused_trace(_block(40, channel=1))
    assert state.get_focused_trace_snapshot().samples_uv.size == 0


def test_snaps_displays_same_unit_range_as_grid(qapp) -> None:
    from intan_realtime_sorter.ui.snaps_panel import TDTSnapsWorkbench

    state = UIStateStore(num_channels=1)
    state.record_snippets([_spike(u * 100, u) for u in range(1, MAX_DISPLAY_UNITS + 1)])
    panel = TDTSnapsWorkbench()
    try:
        panel.refresh_from_state(state, state.get_firing_rates())
        for uid in range(1, MAX_DISPLAY_UNITS + 1):
            assert not panel._snap_boxes[uid].isHidden()
            assert panel.snap_wave_curves[uid].getData()[0].size > 0
            assert panel.zoom_unit_curves[uid].getData()[0].size > 0
    finally:
        panel.close()


def test_negative_timestamps_and_gaps_keep_history_but_split_live_isi():
    state = UIStateStore(num_channels=1, sample_rate_hz=20000.0)
    state.record_focused_trace(_block(-24))
    state.record_snippets([_spike(-23, 1), _spike(-17, 1)])
    snap = state.get_raster_snapshot([0])
    assert snap.event_count == 2 and not snap.history_truncated
    assert snap.window_start_s <= snap.x_seconds[0] < snap.x_seconds[1] < 0
    state.record_focused_trace(_block(0))
    state.record_snippets([_spike(1, 1)])
    assert state.get_channel_detail_snapshot(0).timestamps_by_unit[1].tolist() == [1]
    assert state.get_raster_snapshot([0]).event_count == 3
