"""UI 纯逻辑层与 PySide6 + pyqtgraph 无头图形界面综合测试。"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from intan_realtime_sorter.core.types import (
    ChannelConfig,
    SpikeEvent,
    SpikeSnippet,
    UnitTemplate,
)
from intan_realtime_sorter.io.mock_source import MockDataSource
from intan_realtime_sorter.sorting import list_sorters
from intan_realtime_sorter.ui.state import (
    MAX_WAVEFORMS_PER_CHANNEL,
    UIStateStore,
    build_nan_joined_curves,
    parse_channel_query,
    parse_channel_query_with_warnings,
    select_sorted_channels,
    select_top_active_channels,
)


def _make_1024_channels() -> list[ChannelConfig]:
    return [
        ChannelConfig(
            channel_index=idx,
            native_name=f"{chr(65 + idx // 128)}-{idx % 128:03d}",
            port=chr(65 + idx // 128),
        )
        for idx in range(1024)
    ]


def test_parse_channel_query_supports_indices_names_ranges_and_ports() -> None:
    channels = _make_1024_channels()

    assert parse_channel_query("0, 5, 33, 142", channels) == [0, 5, 33, 142]
    assert parse_channel_query("A-005, B-012, a-5", channels) == [5, 140]
    assert parse_channel_query("0-3, 128..130", channels) == [0, 1, 2, 3, 128, 129, 130]
    assert parse_channel_query("Port B", channels, max_select=4) == [128, 129, 130, 131]

    with pytest.raises(ValueError):
        parse_channel_query("", channels)
    with pytest.raises(ValueError):
        parse_channel_query("1024", channels)
    with pytest.raises(ValueError):
        parse_channel_query("Z-999", channels)


def test_select_top_active_and_sorted_channels() -> None:
    rates = np.zeros(1024, dtype=np.float32)
    rates[142] = 55.0
    rates[5] = 42.0
    rates[33] = 42.0
    rates[888] = 19.5

    top3 = select_top_active_channels(rates, top_n=3)
    assert top3 == [142, 5, 33]

    templates = {
        33: [
            UnitTemplate(
                channel_index=33,
                unit_id=1,
                mean_waveform_uv=np.zeros(60, dtype=np.float32),
            )
        ]
    }
    observed = {5: {1, 2}, 10: {0}}
    assert select_sorted_channels(templates, observed, max_count=16) == [5, 33]


def test_build_nan_joined_curves_vectorized_format() -> None:
    wfs = [
        np.arange(4, dtype=np.float32),
        np.arange(4, dtype=np.float32) + 10.0,
    ]
    x_axis = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    x_joined, y_joined = build_nan_joined_curves(wfs, x_axis)

    assert x_joined.shape == (10,)
    assert y_joined.shape == (10,)
    assert np.isnan(x_joined[4]) and np.isnan(x_joined[9])
    assert np.isnan(y_joined[4]) and np.isnan(y_joined[9])
    np.testing.assert_allclose(y_joined[:4], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(y_joined[5:9], [10.0, 11.0, 12.0, 13.0])

    empty_x, empty_y = build_nan_joined_curves([], x_axis)
    assert empty_x.size == 0 and empty_y.size == 0


def test_state_store_rolling_buffers_and_raster_alignment() -> None:
    store = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
    t0 = 100.0
    events = [SpikeEvent(timestamp=3000, channel_index=5) for _ in range(10)]
    events.extend(SpikeEvent(timestamp=3000, channel_index=142) for _ in range(4))
    store.record_spike_events(events, now_s=t0)
    rates = store.get_firing_rates(now_s=t0)
    assert rates[5] > rates[142] > 0.0

    # 每通道网格缓存不超过 MAX_WAVEFORMS_PER_CHANNEL（100）条
    snippets = [
        SpikeSnippet(
            timestamp=1000 + i * 100,
            channel_index=5,
            waveform_uv=np.full(60, float(-i), dtype=np.float32),
            unit_id=1 if i % 2 == 0 else 2,
            feature_coords=np.array([float(i), float(-i)], dtype=np.float32),
        )
        for i in range(130)
    ]
    store.record_snippets(snippets)
    snap = store.get_channel_snapshot(5)
    assert len(snap.raw_waveforms) == MAX_WAVEFORMS_PER_CHANNEL
    assert snap.unit_count == 2

    raster = store.get_raster_snapshot(active_channels=[5, 142], window_seconds=5.0)
    assert "Ch05-U1" in raster.row_labels
    assert "Ch05-U2" in raster.row_labels
    assert raster.x_seconds.size == 130


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pyside6_widgets = pytest.importorskip("PySide6.QtWidgets")
    pg = pytest.importorskip("pyqtgraph")
    pg.setConfigOptions(antialias=False, useOpenGL=False)

    app = pyside6_widgets.QApplication.instance()
    if app is None:
        app = pyside6_widgets.QApplication([])
    return app


class _SpyMockSource(MockDataSource):
    """记录 set_active_waveform_channels 调用历史以便测试断言。"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.channel_switch_history: list[list[int]] = []

    def set_active_waveform_channels(self, channel_indices) -> None:
        self.channel_switch_history.append([int(ch) for ch in channel_indices])
        super().set_active_waveform_channels(channel_indices)


def _pump_events_until(app, predicate, timeout_s: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_mainwindow_controls_channel_filtering_sorter_hotswap_and_render(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    sources_created: list[_SpyMockSource] = []

    def factory(key: str):
        if key == "mock":
            src = _SpyMockSource(
                num_channels=1024,
                sample_rate_hz=30000.0,
                block_size=128,
                spike_prob_per_block=0.45,
                realtime=False,
            )
            sources_created.append(src)
            return src
        from intan_realtime_sorter.io import RHXClient

        return RHXClient()

    win = MainWindow(
        default_source="mock",
        default_sorter="pca_gmm_online",
        default_grid_size=16,
        auto_connect=False,
        auto_start=False,
        source_factory=factory,
        calib_duration_s=0.25,
    )
    try:
        win.show()
        qapp.processEvents()

        # 验证中文控件与算法下拉框自动同步 registry
        registered = {item["name"] for item in list_sorters()}
        combo_sorters = {
            win.sorter_combo.itemData(i) for i in range(win.sorter_combo.count())
        }
        assert registered.issubset(combo_sorters)
        assert "16" in win.grid_size_combo.currentText()
        assert "UI 刷新:" in win.fps_label.text()
        assert "丢帧数:" in win.dropped_label.text()

        # 连接并启动模拟采集
        assert win.connect_source() is True
        assert len(sources_created) == 1
        src = sources_created[0]
        assert win.start_acquisition() is True

        # 触发后台校准并在不阻塞主线程的前提下等待完成
        win._on_calibrate_clicked()
        assert _pump_events_until(
            qapp,
            lambda: win.state.get_status_snapshot().is_calibrated,
            timeout_s=5.0,
        )

        # 继续跑几帧让已分选 Spike 进入通道网格与 Raster
        _pump_events_until(
            qapp,
            lambda: win.state.get_channel_snapshot(0).unit_count >= 1
            and len(win.state.get_channel_snapshot(0).raw_waveforms) >= 2,
            timeout_s=3.0,
        )
        win._on_ui_tick()
        qapp.processEvents()

        tile0 = win.channel_grid._tiles[0]
        raw_x, _ = tile0.raw_curve.getData()
        assert raw_x is not None and len(raw_x) > 0
        assert "单元" in tile0.unit_badge.text()

        # 验证 Raster 存在 Ch00-U1 等分选单元轨道，且轨道高度充足不拥挤
        assert any("-U" in lbl for lbl in win.raster_panel._last_row_labels)
        assert (
            win.raster_panel.plot_widget.minimumHeight()
            >= len(win.raster_panel._last_row_labels) * 20
        )

        # 验证显示模式切换（分栏 <-> 同框叠加）和 16 <-> 32 通道切换
        win.display_mode_combo.setCurrentIndex(win.display_mode_combo.findData("overlay"))
        assert tile0.display_mode == "overlay"
        win.display_mode_combo.setCurrentIndex(win.display_mode_combo.findData("split"))
        assert tile0.display_mode == "split"

        win.grid_size_combo.setCurrentIndex(win.grid_size_combo.findData(32))
        assert len(win.channel_grid.active_channels) == 32
        win.grid_size_combo.setCurrentIndex(win.grid_size_combo.findData(16))
        assert len(win.channel_grid.active_channels) == 16

        # 验证跨区搜索筛选调用 source.set_active_waveform_channels(...)
        win.heatmap_panel.search_input.setText("0, 5, 33, 142")
        win.heatmap_panel.apply_search_query()
        assert src.channel_switch_history[-1] == [0, 5, 33, 142]
        assert win.channel_grid.active_channels == [0, 5, 33, 142]

        win.heatmap_panel.search_input.setText("A-005, B-012")
        win.heatmap_panel.apply_search_query()
        assert src.channel_switch_history[-1] == [5, 140]

        # 验证 Top 16 / Top 32 一键筛选
        win.heatmap_panel.top16_btn.click()
        assert len(src.channel_switch_history[-1]) == 16
        win.heatmap_panel.top32_btn.click()
        assert len(src.channel_switch_history[-1]) == 32

        # 验证「仅看已分选」筛选
        win.heatmap_panel.sorted_only_btn.click()
        assert len(win.channel_grid.active_channels) >= 1

        # 验证双击小窗弹出详情对话框（2D 特征散点图 + 实时 ISI 直方图）
        win.channel_grid.channelDoubleClicked.emit(0)
        qapp.processEvents()
        assert 0 in win._detail_dialogs
        dlg = win._detail_dialogs[0]
        dlg.refresh()
        assert "实时违规率" in dlg.isi_stats_label.text()
        assert len(dlg.scatter_item.data) > 0
        dlg.close()

        # 验证全局阈值调节同步
        win.threshold_spin.setValue(-65.0)
        assert win.worker.global_threshold_uv == -65.0

        # 验证运行中热切换分选算法（pca_gmm_online -> threshold_only）
        thr_idx = win.sorter_combo.findData("threshold_only")
        assert thr_idx >= 0
        win.sorter_combo.setCurrentIndex(thr_idx)
        assert win.state.get_status_snapshot().sorter_name == "threshold_only"
        assert win.state.get_status_snapshot().is_calibrated is False
    finally:
        win.close()
        qapp.processEvents()
        assert win.worker.is_running is False
        assert win.worker.is_connected is False


def test_rhx_placeholder_connect_is_handled_gracefully(qapp) -> None:
    from intan_realtime_sorter.io.rhx_client import RHXConnectionError
    from intan_realtime_sorter.ui.main_window import MainWindow

    def _failing_factory(_source_key: str):
        raise RHXConnectionError("无法连接 Intan RHX 命令端口 127.0.0.1:5000")

    win = MainWindow(
        default_source="rhx",
        auto_connect=False,
        auto_start=False,
        source_factory=_failing_factory,
    )
    try:
        assert win.connect_source() is False
        assert win.worker.is_connected is False
        last_err = win.state.get_status_snapshot().last_error or ""
        assert "无法连接 rhx" in last_err and "Intan RHX" in last_err
    finally:
        win.close()
        qapp.processEvents()


def test_channel_tile_updates_unit_badge_after_calibration(qapp) -> None:
    from intan_realtime_sorter.ui.channel_grid import ChannelTileWidget

    state = UIStateStore(num_channels=32, sample_rate_hz=20000.0)
    tile = ChannelTileWidget(channel_index=5)
    try:
        tile.refresh(state, rate_hz=12.5)
        assert tile.unit_badge.text() == "0 单元"

        templates = [
            UnitTemplate(
                channel_index=5,
                unit_id=1,
                mean_waveform_uv=np.zeros(60, dtype=np.float32),
            ),
            UnitTemplate(
                channel_index=5,
                unit_id=2,
                mean_waveform_uv=np.zeros(60, dtype=np.float32),
            ),
        ]
        state.set_templates(templates, is_calibrated=True)
        tile.refresh(state, rate_hz=12.5)
        assert tile.unit_badge.text() == "2 单元"
    finally:
        tile.close()


def test_heatmap_adapts_layout_for_32_and_1024_channels(qapp) -> None:
    from intan_realtime_sorter.ui.heatmap_panel import (
        HeatmapOverviewPanel,
        compute_heatmap_grid_dims,
    )

    assert compute_heatmap_grid_dims(32) == (8, 4)
    assert compute_heatmap_grid_dims(1024) == (32, 32)

    panel = HeatmapOverviewPanel()
    try:
        ch32 = _make_1024_channels()[:32]
        panel.set_channels_metadata(ch32)
        assert (panel._cols, panel._rows) == (8, 4)
        assert "32 通道全局总览" in panel._title_label.text()
        assert len(panel._port_sep_lines) == 0

        ch1024 = _make_1024_channels()
        panel.set_channels_metadata(ch1024)
        assert (panel._cols, panel._rows) == (32, 32)
        assert "1024 通道全局总览" in panel._title_label.text()
        assert len(panel._port_sep_lines) == 7
    finally:
        panel.close()


def test_parse_channel_query_gracefully_ignores_out_of_range_channels() -> None:
    ch32 = _make_1024_channels()[:32]
    selected, ignored = parse_channel_query_with_warnings("0, 5, 33, 64", ch32)
    assert selected == [0, 5]
    assert ignored == ["33", "64"]

    selected_range, ignored_range = parse_channel_query_with_warnings("28-35", ch32)
    assert selected_range == [28, 29, 30, 31]
    assert ignored_range == ["28-35→28..31"]

    with pytest.raises(ValueError):
        parse_channel_query_with_warnings("33, 64", ch32)
