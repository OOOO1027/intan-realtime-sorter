"""UI counterexamples for the two-page instrument display, using synthetic signals only."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from test_rhx_client import _make_client, _running_client, _wait_until

from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui import theme

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

    from devtools.run_gui import create_window
    from intan_realtime_sorter.ui.main_window import MainWindow
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "pyqtgraph"):
        raise
    pytest.skip("Install the ui extra for offscreen tests", allow_module_level=True)


@pytest.fixture
def window(qapp: object) -> Iterator[MainWindow]:
    """Run a connected window without advancing the sample clock in the background."""
    w = create_window(["--demo", "32", "pure_noise"])
    try:
        w.resize(1366, 768)
        w.show()
        w._ui_timer.stop()
        assert w.connect_source()
        yield w
    finally:
        w.close()


def _peak(t: int, ch: int = 0, uid: int = 1) -> SpikeSnippet:
    return SpikeSnippet(t, ch, -np.arange(60, dtype=np.float32), uid, np.array([1, 2]))


def _block(rows: list[int], start: int = 0, n: int = 30000) -> WaveformBlock:
    voltage = 40 * np.sin(2 * np.pi * np.arange(n) * 550 / 30000)
    x = np.tile(voltage, (len(rows), 1)).astype(np.float32)
    return WaveformBlock(start, 30000, np.array(rows, np.int32), x)


def _display(w: MainWindow) -> None:
    w._last_heatmap_t = 0
    w._on_ui_tick()


def test_b01_summary_counts_exposed_not_selected(window: MainWindow) -> None:
    """Stopped and never-seen rows must not be confused with present grid membership."""
    w = window
    w.state.commit_batch([_block([0, 1])], [_peak(75), _peak(120, 1, 0)], [], None, {})
    w.state.commit_batch([_block([1, 2], 33000)], [_peak(33090, 2)], [], None, {})
    _display(w)
    assert w.grab().width() == 1366
    text = " ".join(x.text() for x in w.findChildren(QLabel) if x.isVisible())
    for part in (
        "算过 3 路",
        "未算 29 路",
        "在算 2",
        "3 峰",
        "4.00 通道秒",
        "0.75 Hz",
        "缺口 3000",
        "仿真",
        "本段",
    ):
        assert part in text
    assert "赫兹" in w.rate_label.toolTip()
    assert "未分组 1" in w.rate_label.text()


def test_b02_one_clock_and_one_rank(window: MainWindow) -> None:
    """Array event order must win over local counts, including a silent output."""
    w = window
    events = [(0, SpikeEvent(i * 50, 2)) for i in range(9)] + [(0, SpikeEvent(5, 0))]
    w.state.commit_batch(
        [_block([0, 1, 2])],
        [_peak(i * 100) for i in range(15)] + [_peak(10, 2, 2), _peak(50, 2, 3)],
        events,
        None,
        {"spike_channels": tuple(range(32))},
    )
    _display(w)
    h = w.heatmap_panel
    assert "本段" in h.rank_label.text() and "事件" in h.rank_label.text()
    assert h.rank_label.text().index("A-002") < h.rank_label.text().index("A-000")
    assert "2 组" in h.rank_label.text()
    assert h._last_rates[2] == 9 and h._last_rates[0] == 1
    h.top16_btn.click()
    assert w.worker.active_channels[:2] == [2, 0]


def test_b09_total_opens_all_six_destinations_and_clear(window: MainWindow) -> None:
    """Clicking the group total must expose all grades for that exact epoch."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(60), _peak(100, uid=3)], [], None, {})
    _display(w)
    assert "2 组" in w.groups_btn.text() and "合格 0" in w.groups_btn.text()
    w.groups_btn.click()
    assert w.grade_label.isVisible()
    for name in ("良好分离 0", "多单元 0", "噪声 0", "样本不足 2", "待评 0", "坏道组 0"):
        assert name in w.grade_label.text()
    w.clear_btn.click()
    _display(w)
    assert "0 组" in w.groups_btn.text() and "样本不足 0" in w.grade_label.text()


def test_b10_four_states_have_different_marks(window: MainWindow) -> None:
    """Screening, absent, silent and stopped channels must remain distinct without hue."""
    w = window
    w.state.set_signal_metadata({0: (2e6, -70)}, False)
    w.worker._pre.classes[0] = "open"
    w.worker.set_global_threshold(-50)
    w.worker._ingest([(0, _block([0, 1, 3], n=128))], [], w.worker._source, False)
    w.state.set_active_channels([0, 1])
    _display(w)
    canvas = w.heatmap_panel._canvas
    assert [canvas.statuses[i] for i in range(4)] == ["已屏蔽", "无事件", "未观察", "已停止计算"]
    assert len({canvas.badge(i) for i in range(4)}) == 4
    assert 0 in canvas.bad_channels and 3 not in canvas.bad_channels


def test_b12_zoom_keeps_native_hit_targets(qapp: object) -> None:
    """Port H starts at global index 896 and cannot select A-000."""
    w = create_window(["--demo", "1024", "standard_2unit"])
    try:
        assert w.connect_source()
        h = w.heatmap_panel
        h.port_combo.setCurrentIndex(h.port_combo.findData("H"))
        assert "端口 H" in h._title_label.text() and "128 道" in h._title_label.text()
        canvas = h._canvas
        assert canvas._channel_at(canvas._cell_rect(896).center()) == 896
        assert canvas._channel_at(canvas._cell_rect(1023).center()) == 1023
        QTest.mouseClick(
            canvas, Qt.LeftButton, Qt.ShiftModifier, canvas._cell_rect(899).center().toPoint()
        )
        assert w.worker.active_channels == [899]
        assert w.snaps_panel.focused_channel == 0
    finally:
        w.close()


def test_b17_relative_luminance_and_text(qapp: object) -> None:
    """Check every actual swatch including the former mid-ramp failures."""
    lut = theme.build_heatmap_lut()[:, :3] / 255
    linear = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
    y = linear @ [0.2126, 0.7152, 0.0722]
    assert np.all(np.diff(y) <= 0)
    for rgb, value in zip(theme.build_heatmap_lut(), y):
        ink = theme.cell_ink(rgb[:3])
        assert ink in ("#000000", "#FFFFFF")
        ratio = (value + 0.05) / 0.05 if ink == "#000000" else 1.05 / (value + 0.05)
        assert ratio >= 4.5


def test_b21_group_badge_and_explicit_snaps_navigation(window: MainWindow) -> None:
    """U3 denotes one identifier, not three groups."""
    w = window
    w.state.commit_batch([_block([5])], [_peak(100, 5, 3)], [], None, {})
    _display(w)
    h = w.heatmap_panel
    assert h._canvas.badge(5) == "1 组"
    h._on_channel_clicked(5, True)
    assert w.snaps_panel.focused_channel == 0
    h.snaps_btn.click()
    assert w.right_tabs.currentWidget() is w.snaps_panel and w.snaps_panel.focused_channel == 5


def test_b18_means_without_calibration_and_marker_shapes(window: MainWindow) -> None:
    """Online groups have no calibration templates, but must still show opaque means."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(i * 30, 0, i) for i in range(1, 9)], [], None, {})
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    p = w.snaps_panel
    assert len({item.opts["symbol"] for item in p.pca_scatters.values()}) == 8
    assert theme.UNIT_COLORS[0] == "#E8B000"
    QTest.mouseClick(p.snap_headers[2], Qt.LeftButton)
    assert "U2" in p.snap_headers[2].text() and "选中" in p.snap_headers[2].text()
    assert p.zoom_tpl_curves[2].opts["pen"].color().getRgb() == (255, 255, 255, 255)
    np.testing.assert_allclose(p.snap_tpl_curves[2].yData, -np.arange(60))


def test_b20_snaps_spectra_and_epoch_not_preview(window: MainWindow) -> None:
    """A 550 Hz sine and a 125 Hz train must survive trace decimation and preview limits."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(t) for t in range(40, 30000, 240)], [], None, {})
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    p = w.snaps_panel
    header = p.snap_headers[1].text()
    assert "125 峰" in header and "125.00 Hz" in header and "待评" in header
    for line, frequency in [(p.voltage_curve, 550), (p.event_curve, 125)]:
        x, y = line.getData()
        assert abs(x[y.argmax()] - frequency) <= 1
    assert {50, 150, 550} <= {mark.value() for mark in p.harmonic_marks}
    p.set_channel(30)
    _display(w)
    assert p.voltage_curve.xData is None and p.event_curve.xData is None


def test_b04_read_only_missing_output_preserves_existing_selection(qapp: object) -> None:
    """A read-only click on a disabled HIGH must not evict a live channel."""
    with _running_client(channels_per_port=(32,), pre_enable=((0, "high"),)) as (server, _):
        w = MainWindow(source_factory=lambda _: _make_client(server))
        try:
            assert w.connect_source() and w.start_acquisition()
            _display(w)
            h = w.heatmap_panel
            h._on_channel_clicked(23, False)
            assert "需要在 RHX 里打开这一路的输出" in h.filter_hint_label.text()
            assert w.worker.active_channels == [0]
            assert not server.flags[23, "high"]
            w.snaps_panel.set_channel(23)
            w.right_tabs.setCurrentIndex(1)
            assert "需要在 RHX 里打开这一路的输出" in w.snaps_panel._snap_empty_label.text()
            assert w.snaps_panel.join_btn.isHidden()
        finally:
            w.close()


def test_b04_join_replaces_only_oldest_on_explicit_click(window: MainWindow) -> None:
    """Selecting a Snaps target alone is independent of the observation group."""
    w = window
    p = w.snaps_panel
    p.set_channel(25)
    w.right_tabs.setCurrentIndex(1)
    assert w.worker.active_channels == list(range(16))
    assert not p.join_btn.isHidden() and "A-000" in p.join_btn.toolTip()
    p.join_btn.click()
    assert w.worker.active_channels == [*range(1, 16), 25]


def test_b11_channel_override_is_real_then_follows(window: MainWindow) -> None:
    """Control and plotted threshold must match the actual local detector."""
    w = window
    assert any("全局默认" in x.text() for x in w.findChildren(QLabel))
    w.auto_threshold_check.setChecked(False)
    w.right_tabs.setCurrentIndex(1)
    p = w.snaps_panel
    p.plus_btn.click()
    w.threshold_spin.setValue(-55)
    _display(w)
    assert w.state.get_channel_threshold(0) == p.trace_thr_line.value() == -45
    assert w.state.get_channel_threshold(1) == -55
    assert "A-000" in w.overrides_btn.toolTip()
    assert w.worker._source._meta.channels[0].threshold_uv == -45
    x = _block([0, 1], n=128)
    x.samples_uv.fill(0)
    x.samples_uv[:, 40] = -49
    w.worker._ingest([(0, x)], [], w.worker._source, False)
    assert [r.local_candidates for r in w.state.statistics_copy().epochs[-1].channels[:2]] == [1, 0]
    w.overrides_btn.click()
    assert w.state.get_channel_threshold(0) == w.state.get_channel_threshold(1) == -55


def test_b11_auto_updates_skip_independent_channel(window: MainWindow) -> None:
    """An individual offset must survive a fresh rolling estimate and a mode change."""
    w = window
    w.right_tabs.setCurrentIndex(1)
    w.snaps_panel.minus_btn.click()
    w.multiplier_combo.setCurrentIndex(1)
    w.worker._ingest([(0, _block([0, 1]))], [], w.worker._source, False)
    assert w.state.get_channel_threshold(0) == -55
    assert w.state.get_channel_threshold(1) != -55
    w.snaps_panel.follow_btn.click()
    assert w.state.get_channel_threshold(0) == w.state.get_channel_threshold(1)


def test_preprocessing_warns_and_switches_epochs(window: MainWindow) -> None:
    """The menu describes its boundary, and really drives masking and harmonic rejection."""
    w = window
    w.state.record_trace_blocks([_block([0])])
    assert "新段" in w.prep_btn.toolTip()
    mask, notch = w.prep_btn.menu().actions()[:2]
    mask.trigger()
    assert not w.worker._pre.mask_bad_channels
    w.state.record_trace_blocks([_block([0], 30000)])
    notch.trigger()
    assert not w.worker._pre.harmonic_notch
    assert len(w.state.statistics_copy().epochs) == 2
    assert "3.5" in w.multiplier_combo.itemText(1)


def test_b08_failed_reconnect_pins_stop_time(window: MainWindow) -> None:
    """A transient connection error must not make previous results appear live."""
    w = window
    w.state.record_trace_blocks([_block([0])])
    w.disconnect_source()

    def fail(_: str) -> None:
        raise ValueError("missing source")

    w._source_factory = fail
    assert not w.connect_source(silent=True)
    _display(w)
    assert "上次数据源已停止" in w.source_label.text()
    old = w.source_label.text()
    assert old.count(":") >= 2 and "仿真" in old
    w._toast_timer.timeout.emit()
    _display(w)
    assert w.source_label.text() == old


def test_b16_export_link_in_status_bar(
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export the actual session bundle and keep its directory reachable below the tabs."""
    w = window
    w.state.record_trace_blocks([_block([0])])
    monkeypatch.setattr(w, "_confirm_export", lambda _: True)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    w.export_btn.click()
    assert _wait_until(lambda: QApplication.processEvents() or w.export_btn.isEnabled(), 3)
    assert "已导出" in w.statusBar().currentMessage()
    assert w.statusBar().isAncestorOf(w.folder_btn) and w.folder_btn.isVisible()
    assert w.folder_btn.text() == "打开目录"
    assert (w.export_path / "manifest.json").is_file()


def test_b25_drag_defers_scatter_and_restores_it(window: MainWindow, qapp: object) -> None:
    """Dragging reuses row objects, shows the new mean, then restores its scatter."""
    w = window
    p = w.spike_panel
    w.state.commit_batch([_block([15])], [_peak(100, 15)], [], None, {})
    qapp.processEvents()
    _display(w)
    initial = tuple(p._row_pool)
    bar = p._scroll.verticalScrollBar()
    bar.setSliderDown(True)
    bar.setValue(bar.maximum())
    qapp.processEvents()
    row = p._rows[15]
    assert "A-015" in row.header.text() and row._drag_mean.yData is not None
    assert not any(x.isVisible() for x in row._scatters.values())
    bar.setSliderDown(False)
    qapp.processEvents()
    assert tuple(p._row_pool) == initial and row._scatters[1].isVisible()
    assert row._drag_mean.yData is None


def test_b20_rare_waveform_and_small_screen_title(window: MainWindow, qapp: object) -> None:
    """A minority group outside the last 100 peaks still has a visible preview and label."""
    w = window
    peaks = [_peak(20, uid=0), _peak(80, uid=2)] + [_peak(i * 100) for i in range(1, 251)]
    w.state.commit_batch([_block([0])], peaks, [], None, {})
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    qapp.processEvents()
    p = w.snaps_panel
    assert w.grab().size().width() == 1366
    assert p.snap_wave_curves[0].yData is not None
    assert p.snap_tpl_curves[2].yData is not None
    for button in p.snap_headers.values():
        assert button.height() >= button.sizeHint().height()
        assert button.width() >= button.sizeHint().width()
        assert p.snap_scroll.viewport().height() >= p.snap_container.minimumSizeHint().height()


def test_b09_new_segment_does_not_display_old_group_as_unassigned(window: MainWindow) -> None:
    """A changed default starts a segment without importing earlier waveforms as new peaks."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(500, uid=4)], [], None, {})
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    assert 4 in w.snaps_panel.snap_headers
    w.auto_threshold_check.setChecked(False)
    w.state.commit_batch([_block([0], start=30000)], [_peak(30010, uid=1)], [], None, {})
    _display(w)
    assert set(w.snaps_panel.snap_headers) == {1}
    assert "1 组" in w.groups_btn.text()
    assert len(w.state.statistics_copy().epochs) == 2


def test_b02_detail_uses_displayed_cut(window: MainWindow) -> None:
    """A detail dialog cannot show a newer numerator than the visible heatmap."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(60)], [], None, {})
    _display(w)
    w.state.commit_batch([_block([0], start=30000)], [], [], None, {})
    w._open_channel_detail(0)
    dialog = w._detail_dialogs[0]
    dialog.refresh()
    assert "本段本地 1.00 Hz" in dialog.summary_label.text()
    _display(w)
    assert "本段本地 0.50 Hz" in dialog.summary_label.text()


def test_b11_overrides_stay_visible_before_the_next_timer(window: MainWindow) -> None:
    """Editing the manual default cannot temporarily redraw an independent line."""
    w = window
    w.auto_threshold_check.setChecked(False)
    w.right_tabs.setCurrentIndex(1)
    w.snaps_panel.plus_btn.click()
    w.threshold_spin.setValue(-65)
    assert w.snaps_panel.trace_thr_line.value() == -45
    assert "A-000" in w.overrides_btn.text()


def test_b04_full_read_only_grid_accepts_enabled_subset(qapp: object) -> None:
    """Grid size changes should not throw away enabled outputs or select blocked ones."""
    with _running_client(channels_per_port=(32,), pre_enable=((0, "high"), (26, "high"))) as (
        server,
        _,
    ):
        w = MainWindow(source_factory=lambda _: _make_client(server))
        try:
            assert w.connect_source() and w.start_acquisition()
            w._apply_active_channels([0])
            w.grid_size_combo.setCurrentIndex(1)
            assert w.worker.active_channels == [0, 26]
            assert server.flags[26, "high"]
            w.snaps_panel.set_channel(15)
            w.right_tabs.setCurrentIndex(1)
            assert w.snaps_panel.join_btn.isHidden()
        finally:
            w.close()


def test_b01_segment_id_matches_export_and_empty_notice_stays_below(window: MainWindow) -> None:
    """The visible segment identifier must use the same zero origin as the bundle."""
    w = window
    w.export_btn.click()
    assert "暂无可导出" in w.statusBar().currentMessage()
    w.state.record_trace_blocks([_block([0])])
    _display(w)
    assert "分段 0" in w.source_label.text()
    assert w.state.statistics_copy().epochs[0].epoch_id == 0


def test_b18_triangles_point_like_the_caption(window: MainWindow) -> None:
    """Scatter triangles for U3 and U5 must point the way the visible glyphs do."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(120, uid=3), _peak(210, uid=5)], [], None, {})
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    for uid, glyph, shape in [(3, "△", "t1"), (5, "▽", "t")]:
        assert glyph in w.snaps_panel.snap_headers[uid].text()
        assert w.snaps_panel.pca_scatters[uid].opts["symbol"] == shape


def test_b17_heatmap_steps_clear_the_background(qapp: object) -> None:
    """Zero activity must still be legible against the heatmap background."""
    from intan_realtime_sorter.ui.heatmap_panel import LEGEND_STEPS

    lut = theme.build_heatmap_lut()[list(LEGEND_STEPS), :3] / 255
    # 零值格与底色同为浅色，用双框内的黑边和数值文字区分。
    assert theme.cell_ink(lut[0] * 255) == "#000000"
    y = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
    y = y @ [0.2126, 0.7152, 0.0722]
    assert (y[0] + 0.05) / 0.05 >= 4.5
    assert np.min(-np.diff(np.cbrt(y))) >= 0.05


def test_b09_sorted_filter_ignores_empty_templates(window: MainWindow) -> None:
    """A calibration-only template cannot create a group on the selected sample cut."""
    from intan_realtime_sorter.core.types import UnitTemplate

    w = window
    w.state.set_templates([UnitTemplate(1, 2, np.zeros(60, np.float32))], True)
    w.state.commit_batch([_block([0, 1])], [_peak(100)], [], None, {})
    _display(w)
    w.heatmap_panel.sorted_only_btn.click()
    assert w.worker.active_channels == [0]


def test_b04_join_visible_for_precomputed_replay(window: MainWindow) -> None:
    """Availability of a trace on disk does not place a channel in the row view."""
    w = window
    w.state.set_signal_metadata({}, True)
    w.state.commit_batch([_block([25])], [_peak(100, 25)], [], None, {})
    w.snaps_panel.set_channel(25)
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    assert 25 not in w.worker.active_channels
    assert not w.snaps_panel.join_btn.isHidden()
    w.snaps_panel.join_btn.click()
    assert 25 in w.worker.active_channels


def test_b08_sealed_channels_do_not_look_live(window: MainWindow) -> None:
    """A replay can end while the last active channel is still on screen."""
    w = window
    w.state.commit_batch([_block([0])], [_peak(100)], [], None, {})
    w.right_tabs.setCurrentIndex(1)
    w.state.new_epoch("end")
    _display(w)
    assert "结束时 1 路" in w.coverage_label.text()
    assert "观察中" not in w.snaps_panel._info_label.text()
    w.right_tabs.setCurrentWidget(w.row_view_page)
    w._on_ui_tick()
    assert "观察中" not in w.heatmap_panel._hover_label.text()
    assert w.heatmap_panel._canvas.badge(0) == "1 组"


def test_b09_detail_counts_all_groups_on_cut(window: MainWindow) -> None:
    """The last 600 waveforms are a preview, not a full group census."""
    w = window
    events = [_peak(5, uid=7)] + [_peak(n * 20) for n in range(1, 605)]
    w.state.commit_batch([_block([0])], events, [], None, {})
    _display(w)
    w._open_channel_detail(0)
    assert "2 组" in w._detail_dialogs[0].summary_label.text()


def test_b04_writable_join_updates_waveform_outputs(qapp: object) -> None:
    """Run the real client against a local test server with writes explicitly enabled."""
    with _running_client(channels_per_port=(32,)) as (server, _):
        w = MainWindow(source_factory=lambda _: _make_client(server))
        try:
            w.access_combo.setCurrentText("可写")
            assert w.connect_source() and w.start_acquisition()
            w.snaps_panel.set_channel(23)
            w.right_tabs.setCurrentIndex(1)
            _display(w)
            assert not server.flags[23, "high"] and not w.snaps_panel.join_btn.isHidden()
            w.snaps_panel.join_btn.click()
            assert _wait_until(lambda: 23 in w.worker.active_channels, 3)
            assert 23 in w.worker.active_channels and server.flags[23, "high"]
            assert 0 not in w.worker.active_channels and not server.flags[0, "high"]
        finally:
            w.worker.disconnect()
            w.close()


def test_b10_source_events_are_distinct_from_local_silence(window: MainWindow) -> None:
    """An RHX rate and a local waveform with zero peaks can coexist on a closed segment."""
    w = window
    w.state.commit_batch(
        [_block([0])], [], [(0, SpikeEvent(10, 0))], None, {"spike_channels": (0,)}
    )
    w.state.new_epoch("end")
    w.right_tabs.setCurrentIndex(1)
    _display(w)
    w.right_tabs.setCurrentWidget(w.row_view_page)
    w._on_ui_tick()
    h = w.heatmap_panel
    assert h._last_rates[0] == 1 and h._canvas.badge(0) == "○"
    assert "本地无峰" in h._hover_label.text()
    assert "本地无峰" in w.snaps_panel._info_label.text()
    assert "等待" not in w.snaps_panel._snap_empty_label.text()
