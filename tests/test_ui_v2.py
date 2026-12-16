"""Regression checks for the four linked workspaces."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from intan_realtime_sorter.core.types import SpikeSnippet
from intan_realtime_sorter.ui.state import UIStateStore

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

    from intan_realtime_sorter.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app() -> QApplication:
    """Keep a single offscreen application alive."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    return qt.QApplication.instance() or qt.QApplication([])


@pytest.fixture
def win(app: QApplication) -> Iterator[MainWindow]:
    """Close workers and timers after each test."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    window = MainWindow()
    yield window
    window.close()
    app.processEvents()


def test_palette(app) -> None:
    """Check categorical encodings and luminance under both Machado transforms."""
    from intan_realtime_sorter.ui import theme as t

    assert (
        list(t.UNIT_PALETTE)
        == "#189CF0 #A86018 #A830CC #0C846C #FC1884 #0060FC #A878B4 #18B400".split()
    )
    assert [t.status_color(k) for k in ("normal", "warning", "bad", "error")] == list(
        t.UNIT_PALETTE[:4]
    )
    assert len({t.unit_symbol(i) for i in range(9)}) == 9
    assert t.unit_color(9) == t.unit_color(1)
    rgb = np.asarray(t.CIVIDIS_LUT_32) / 255
    assert rgb.shape == (32, 3)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    for m in (
        np.eye(3),
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
    ):
        assert np.all(
            np.diff(np.clip(linear @ np.transpose(m), 0, 1) @ [0.2126, 0.7152, 0.0722]) > 0
        )


def test_snapshot_cache() -> None:
    """Invalidate cached tables on display resets and algorithm boundaries."""
    state = UIStateStore(32)
    first = state.get_statistics_snapshot()
    assert state.get_statistics_snapshot() is first
    state.clear_data()
    second = state.get_statistics_snapshot()
    assert second is not first
    state.clear_sorting_state()
    assert state.get_statistics_snapshot()["summary"]["epoch_id"] == 1


def test_sources(win, tmp_path: Path) -> None:
    """Exercise actual source creation without opening any sockets."""
    from test_replay_and_demo import _header

    assert win.view_tabs.count() == 4 and win.view_tabs.currentIndex() == 0
    assert win._make_source("rhx").config.read_only
    win.source_combo.setCurrentIndex(1)
    assert not win._make_source("control").config.read_only
    win.source_combo.setCurrentIndex(3)
    for size in (64, 128, 1024):
        win.demo_channels_combo.setCurrentText(str(size))
        for i in range(4):
            win.demo_scenario_combo.setCurrentIndex(i)
            src = win._make_source("demo")
            assert src.scenario == win.demo_scenario_combo.currentData()
            assert src.connect().num_channels == size
            src.disconnect()
    file = tmp_path / "sample.rhd"
    file.write_bytes(_header(2) + np.arange(128, dtype="<i4").tobytes() + bytes(256))
    win.source_combo.setCurrentIndex(2)
    win.replay_path = str(file)
    assert win.connect_source() and win.start_acquisition()
    assert win.state.channels[0].native_name == "F-000"
    win.pause_btn.click()
    assert win.pause_btn.text() == "继续"


def _snippets(state: UIStateStore, ids: list[int]) -> None:
    state.record_snippets(
        [
            SpikeSnippet(
                timestamp=t, channel_index=0, waveform_uv=np.arange(60, dtype=np.float32), unit_id=u
            )
            for t, u in zip([0, 30, 300, 330, 600, 800, 900, 1200, 1500], ids)
        ]
    )


def test_isi_and_slots(win) -> None:
    """Never count cross-unit intervals or retain holes after retiring units."""
    from intan_realtime_sorter.ui.channel_detail_dialog import ChannelDetailDialog

    state = win.state
    _snippets(state, [1, 2, 1, 2])
    dlg = ChannelDetailDialog(0, state)
    assert "0.00%" in dlg.isi_stats_label.text()
    dlg.close()
    row = win.spike_panel._rows[0]
    panel = win.snaps_panel
    for ids in ([1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 5], [3, 4, 9]):
        state.clear_sorting_state()
        _snippets(state, ids)
        panel.refresh_from_state(state, state.get_firing_rates())
        row.update_from_state(state, 2)
        assert sorted(panel.snap_plots) == ids[:4]
        assert len(panel.slots) == 4
        if len(ids) > 4:
            panel.next_btn.click()
            assert sorted(panel.snap_plots) == ids[4:8]
        assert list(row._panes) == ids[:4]
        assert [row.units_layout.indexOf(w) for w in row._panes.values()] == list(
            range(min(4, len(ids)))
        )


def test_failed_start(win, monkeypatch) -> None:
    """A failed start is never announced as a successful connection."""
    win.source_combo.setCurrentIndex(3)

    def fail() -> None:
        raise RuntimeError("startup failure")

    monkeypatch.setattr(win.worker, "start_acquisition", fail)
    win._connect_worker(0, "demo", 4194304)
    assert not win.worker.is_connected
    assert "已连接" not in win._toast.text()
    assert "startup failure" in win.state.get_status_snapshot().last_error


@pytest.mark.parametrize("size", [128, 1024])
def test_live_dashboard(win, app, size: int, tmp_path: Path, monkeypatch) -> None:
    """Exercise live sampling, denominator labels, export, freeze and frame budget."""
    from PySide6.QtWidgets import QFileDialog

    win.source_combo.setCurrentIndex(3)
    win.demo_channels_combo.setCurrentText(str(size))
    win.show()
    win._ui_timer.stop()
    assert win.connect_source() and win.start_acquisition()
    times = []
    for _ in range(60):
        start = time.perf_counter()
        win._on_ui_tick()
        app.processEvents()
        times.append((time.perf_counter() - start) * 1000)
        time.sleep(max(0, 0.04 - times[-1] / 1000))
    assert np.percentile(times, 95) < 40
    assert f"识别 {size}" in win.kpi_cards[0].text() and "在算 16" in win.kpi_cards[0].text()
    assert win.overview_panel.histogram_counts[-1] == size - 16
    win.freeze_btn.click()
    events = win.kpi_cards[1].text()
    n = win.state.get_global_kpis()["local_candidates"]
    time.sleep(0.15)
    win._on_ui_tick()
    assert win.kpi_cards[1].text() == events
    assert win.state.get_global_kpis()["local_candidates"] > n
    win.freeze_btn.click()
    epoch = win.state.epoch_id
    win.clear_screen_btn.click()
    assert win.state.epoch_id == epoch
    win.clear_btn.click()
    assert win.state.epoch_id == epoch + 1 and win.worker.is_running
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    win.export_btn.click()
    deadline = time.monotonic() + 6
    while not win.export_btn.isEnabled() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert {f.name for f in tmp_path.rglob("*") if f.is_file()} == {
        "summary.csv",
        "channels.csv",
        "units.csv",
        "events.csv",
        "windows_2ms.csv",
        "gaps.csv",
        "manifest.json",
    }


def test_distinct_spectra_and_threshold(win) -> None:
    """The rhythm view must use event bins, not voltage data."""
    focus = win.snaps_panel
    win.view_tabs.setCurrentIndex(2)
    win.state.set_channel_threshold(0, -93)
    focus.refresh_from_state(win.state, win.state.get_firing_rates())
    assert focus.trace_thr_line.value() == -93
    focus.trace_thr_line.setValue(-95)
    focus.trace_thr_line.sigPositionChangeFinished.emit(focus.trace_thr_line)
    assert win.state.get_channel_threshold(0) == -95
    assert focus.rhythm.limit == 250
    assert focus.voltage.limit == 3000
    d = {
        "voltage": {"frequency_hz": np.arange(4), "db": np.arange(4), "harmonic_fraction": 0.1},
        "rhythm": {"frequency_hz": np.arange(4), "db": np.arange(4) * 2},
        "ready": True,
    }
    focus.rhythm.display(d)
    np.testing.assert_equal(focus.rhythm.line.getData()[1], np.arange(4) * 2)


def test_population_clock_and_navigation(win) -> None:
    """Silent windows move forward and selecting the map keeps the subscription."""
    from intan_realtime_sorter.core.types import WaveformBlock

    state = win.state
    state.record_trace_blocks(
        [WaveformBlock(0, 30000, np.array([0], np.int32), np.zeros((1, 30000), np.float32))]
    )
    _snippets(state, [0, 1, 2])
    data = state.get_statistics_snapshot()
    win.overview_panel.display(data)
    win.heatmap_panel._on_channel_clicked(55, False)
    assert win.overview_panel.table.currentRow() == 55
    assert 55 not in state.get_active_channels()
    win.heatmap_panel.activated.emit(55)
    assert win.view_tabs.currentIndex() == 2 and win.snaps_panel.focused_channel == 55
    win.snaps_panel.pin_check.setChecked(True)
    win.spike_panel.focusRequested.emit(9)
    assert win.snaps_panel.focused_channel == 55
    rows, start, end, _, _ = state.population_events(True, 5)
    assert (start, end) == (0, 1) and len(rows) == 3
    win.population_panel.mode_combo.setCurrentIndex(1)
    win.population_panel.display(state.population_events(True, 5))
    assert len(win.population_panel.points[1].data) == 1


def test_start_failure_direct(win, monkeypatch) -> None:
    """Auto-start failure must supersede the earlier metadata toast."""
    win.source_combo.setCurrentIndex(3)
    assert win.connect_source()

    def fail() -> None:
        raise RuntimeError("cannot start")

    monkeypatch.setattr(win.worker, "start_acquisition", fail)
    assert not win.start_acquisition()
    assert "已连接" not in win._toast.text()
    assert not win.worker.is_connected


def test_snapshot_and_epoch_isolation(win) -> None:
    """Keep reference templates on filter changes and clear on channel changes."""
    state = win.state
    win.view_tabs.setCurrentIndex(2)
    p = win.snaps_panel
    _snippets(state, [1, 2])
    p.refresh_from_state(state, state.get_firing_rates())
    p.snapshot_btn.click()
    assert sorted(p._reference) == [1, 2]
    win.harmonic_notch_check.click()
    p.refresh_from_state(state, state.get_firing_rates())
    assert not p.snap_plots and sorted(p._reference) == [1, 2]
    p.set_channel(1)
    assert not p._reference
    win.auto_threshold_mode_combo.setCurrentIndex(2)
    assert win.worker._mode == "rolling" and win.auto_threshold_check.isChecked()
    win.auto_threshold_check.setChecked(False)
    assert win.worker._mode == "manual"


def test_gap_and_occupancy(app) -> None:
    """Never join traces across gaps or pool two units into one occupancy."""
    from intan_realtime_sorter.core.types import WaveformBlock

    s = UIStateStore(1)
    for start in (0, 360):
        s.record_trace_blocks(
            [WaveformBlock(start, 30000, np.array([0], np.int32), np.zeros((1, 240), np.float32))]
        )
    assert len(s.get_channel_trace_snapshot(0).samples_uv) == 240
    _snippets(s, [1, 1, 1, 2, 2])
    snap = s.get_statistics_snapshot()
    assert snap["unit_occupancy"][0, 1] == pytest.approx(1 / 8)
    assert snap["unit_occupancy"][0, 2] == 0
    assert s.population_events(True, 5)[4] == [(240 / 30000, 360 / 30000)]


def test_cli_routes(app, monkeypatch) -> None:
    """Keep legacy command-line options and select the requested source."""
    from intan_realtime_sorter.app import main
    from intan_realtime_sorter.ui import main_window

    options = {}

    def launch(**kwargs) -> int:
        options.update(kwargs)
        return 0

    monkeypatch.setattr(main_window, "launch_gui", launch)
    assert main(["--mock", "--channels", "64", "--rhx-host", "localhost"]) == 0
    assert options["default_source"] == "demo" and options["default_grid_size"] == 64
    assert options["rhx_host"] == "localhost"
    assert main(["--demo-channels", "128", "--demo-scenario", "pure_noise"]) == 0
    assert options["demo_channels"] == 128 and options["demo_scenario"] == "pure_noise"
    assert main(["--replay", "test.rhd"]) == 0
    assert options["default_source"] == "replay" and options["auto_start"]


def test_unit_table_and_port_zoom(win) -> None:
    """Unit-level rows retain their real identifiers across palette cycles."""
    _snippets(win.state, [1, 9, 9])
    panel = win.overview_panel
    panel.display(win.state.get_statistics_snapshot())
    panel.scope.setCurrentIndex(1)
    assert panel.table.rowCount() == 2
    assert "U9" in panel.table.item(1, 1).text()
    panel.table.cellDoubleClicked.emit(1, 1)
    assert win.snaps_panel._selected == 9
    heat = win.heatmap_panel
    heat.port_buttons[7].click()
    assert heat._canvas.ids == list(range(896, 1024))


def test_dense_raster_preserves_counts_per_row(win: MainWindow) -> None:
    """Coincident events in each channel/unit pixel share a single marker."""
    panel = win.population_panel
    panel.mode_combo.setCurrentIndex(1)
    rows = np.repeat([[1.0, 0, 1], [1.0, 1, 1], [1.0, 1, 2]], 5000, axis=0)
    panel.display((rows, 0, 30, 32, []))
    assert [len(panel.points[i].data) for i in (1, 2)] == [2, 1]
    assert "15000" in panel.raster.plotItem.titleLabel.text
    assert np.nansum(panel.rate_line.yData) * 0.05 == pytest.approx(15000)


def test_dense_source_histogram_matches_raw_events(win: MainWindow) -> None:
    """Pre-aggregation preserves raw counts and excludes the exclusive end."""
    from intan_realtime_sorter.core.types import SpikeEvent, WaveformBlock

    state = UIStateStore(1024)
    state.record_trace_blocks([
        WaveformBlock(0, 30000, np.array([0], np.int32), np.zeros((1, 30000), "f"))
    ])
    state.record_spike_events([SpikeEvent(i, i % 1024) for i in range(30001)])
    result = state.population_events(False, 30, pixels=400)
    panel = win.population_panel
    panel.mode_combo.setCurrentIndex(0)
    panel.display(result)
    assert panel.image.image.shape == (360, 400)
    assert panel.image.image.sum() == 30000
    assert np.nansum(panel.rate_line.yData) == pytest.approx(600000)


def test_all_units_and_frozen_controls(win: MainWindow) -> None:
    """Limit only previews, and apply display settings immediately."""
    panel = win.spike_panel
    state = win.state
    row = panel._rows[0]
    state.record_snippets([
        SpikeSnippet(i, 0, np.ones(60, "f"), i, np.array([i, i], "f")) for i in range(6)
    ])
    panel.refresh_from_state(state, state.get_firing_rates())
    assert list(row._panes) == [1, 2, 3, 4]
    assert row._scatters[5].isVisible() and "另 2 组" in row.header.text()
    win.freeze_btn.click()
    panel.preview_combo.setCurrentIndex(1)
    panel.y_combo.setCurrentIndex(1)
    assert len(row._panes) == 6 and row.overlay_plot.viewRange()[1] == [-500, 500]
    snaps = win.snaps_panel
    snaps.refresh_from_state(state, state.get_firing_rates())
    snaps._select(2)
    assert (snaps.scatter.data["size"] == 8).sum() == 1


def test_sorted_filter_isi_and_gapped_mean(win: MainWindow) -> None:
    """Exclude U0 from combined ISI and zero-group rows from sorted channels."""
    from intan_realtime_sorter.core.types import WaveformBlock
    from intan_realtime_sorter.ui.channel_detail_dialog import ChannelDetailDialog

    state = win.state
    state.record_trace_blocks([
        WaveformBlock(0, 30000, np.arange(2, dtype=np.int32), np.ones((2, 30000), "f"))
    ])
    _snippets(state, [0, 0, 1, 0, 1])
    dlg = ChannelDetailDialog(0, state)
    assert "0.00%" in dlg.isi_stats_label.text()
    dlg.close()
    data = state.get_statistics_snapshot()
    panel = win.overview_panel
    data["history"].append(dict(data["history"][0], start_sample=60000, end_sample=90000))
    panel.display(data)
    panel.filter_combo.setCurrentIndex(1)
    assert panel.order == [0]
    assert np.isnan(panel.line.yData[2]) and panel.line.yData[0] == 2.5


def test_focus_override_survives_global_edit(win: MainWindow) -> None:
    """The effective threshold should never flash the global value."""
    win.worker.set_channel_threshold(0, -81)
    win._on_threshold_changed(-55)
    assert win.snaps_panel.trace_thr_line.value() == -81


def test_prepared_local_bitmap_uses_raw_counts_and_colors(win: MainWindow) -> None:
    """A dense window with U0 hidden retains both colored rows and undiluted rates."""
    from intan_realtime_sorter.core.types import WaveformBlock
    from intan_realtime_sorter.ui.population_panel import prepare_population
    from intan_realtime_sorter.ui.theme import unit_qcolor

    state = UIStateStore(2)
    state.record_trace_blocks([
        WaveformBlock(0, 30000, np.arange(2, dtype=np.int32), np.zeros((2, 30000), "f"))
    ])
    wave = np.ones(60, "f")
    state.record_snippets([SpikeSnippet(15000, 0, wave, i) for i in (0, 1, 2)] * 5000)
    result = prepare_population(state, True, 30, 500, False)
    image = result[0].image
    assert result[0].labels == ["0 U1", "0 U2"]
    for uid, row in enumerate(np.split(image, 2), 1):
        marks = row[row[:, :, 3] > 0]
        assert 1 < len(marks) < 64
        assert np.all(marks == unit_qcolor(uid).getRgb())
    panel = win.population_panel
    panel.mode_combo.setCurrentIndex(1)
    panel.u0.setChecked(False)
    panel.display(result)
    assert "10000" in panel.raster.plotItem.titleLabel.text
    assert np.nansum(panel.rate_line.yData) == pytest.approx(200000)


@pytest.mark.parametrize("size", [16, 32])
def test_replay_top_and_focused_rate(win: MainWindow, size: int) -> None:
    """Rank measured channels by replay sample time and show the selected rate."""
    from intan_realtime_sorter.core.types import WaveformBlock

    state = win.state
    win.source_combo.setCurrentIndex(2)
    state.record_trace_blocks([
        WaveformBlock(0, 30000, np.arange(64, dtype=np.int32), np.zeros((64, 3000), "f"))
    ])
    state.record_snippets([SpikeSnippet(100, 60, np.ones(60, "f"))])
    win._on_top_n_requested(size)
    assert len(win.worker.active_channels) == size and win.worker.active_channels[0] == 60
    panel = win.snaps_panel
    panel.set_channel(60)
    panel.refresh_from_state(state, state.get_firing_rates())
    assert panel._info_label.text() == "10.0 Hz"
    row = win.spike_panel._rows[60]
    row.update_from_state(state, state.get_firing_rates()[60])
    assert "10.0 Hz" in row.header.text()


def test_snaps_quality_uses_epoch_and_filters_retired_points(win: MainWindow) -> None:
    """The card and the scatter must not mix old and new windows."""
    from intan_realtime_sorter.core.types import WaveformBlock

    state = win.state
    state.record_trace_blocks([
        WaveformBlock(0, 30000, np.array([0], np.int32), np.zeros((1, 90000), "f"))
    ])
    wave = np.ones(60, "f")
    xy = np.ones(2, "f")
    state.record_snippets([SpikeSnippet(0, 0, wave, 1, xy), SpikeSnippet(1, 0, wave, 1, xy)])
    state.record_snippets([SpikeSnippet(2, 0, wave, 2, xy)])
    state.record_snippets([SpikeSnippet(i * 100, 0, wave, 1, xy) for i in range(1, 600)])
    panel = win.snaps_panel
    panel.statistics = state.get_statistics_snapshot()
    panel.refresh_from_state(state, state.get_firing_rates())
    assert "0.17%" in panel.grade.text()
    assert len(panel.scatter.data) == 400
