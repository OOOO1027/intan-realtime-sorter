"""UI 纯逻辑层与 PySide6 + pyqtgraph 无头图形界面综合测试。"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.core.types import (
    ChannelConfig,
    UnitTemplate,
)
from intan_realtime_sorter.ui.state import (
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

def test_mainwindow_controls_channel_filtering_sorter_hotswap_and_render(qapp, monkeypatch) -> None:
    from intan_realtime_sorter.sorting.catalog import ALGORITHM_CATALOG, MODE_CATALOG
    from intan_realtime_sorter.ui import main_window as main_window_module
    from intan_realtime_sorter.ui.main_window import MainWindow

    # 本用例验证逐通道行视图渲染；临时关闭“只渲染多通道”开关
    monkeypatch.setattr(main_window_module, "ONLY_MULTI_CHANNEL_RENDER", False)

    sources_created: list[_SpyMockSource] = []

    def factory(_key: str):
        src = _SpyMockSource(
            num_channels=128,
            sample_rate_hz=30000.0,
            block_size=128,
            spike_prob_per_block=0.45,
            realtime=False,
        )
        sources_created.append(src)
        return src

    win = MainWindow(
        default_source="rhx",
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
        # 本用例验证行视图：切到行视图页（同时暂停多通道独立分选，避免拖慢采集）
        win.right_tabs.setCurrentWidget(win.row_view_page)

        # 算法 / 模式是两个正交下拉框，最大聚类数独立可调
        combo_algos = {
            win.sorter_combo.itemData(i) for i in range(win.sorter_combo.count())
        }
        assert combo_algos == {item["key"] for item in ALGORITHM_CATALOG}
        combo_modes = {
            win.mode_combo.itemData(i) for i in range(win.mode_combo.count())
        }
        assert combo_modes == {key for key, _label in MODE_CATALOG}
        assert win.max_clusters_spin.minimum() == 1
        assert win.max_clusters_spin.value() == 4
        assert "16" in win.grid_size_combo.currentText()
        assert "UI 刷新:" in win.fps_label.text()
        assert "丢帧数:" in win.dropped_label.text()
        # 隐藏的 SpikeInterface 混合插件不出现在算法下拉里
        assert "spikeinterface_hybrid" not in combo_algos
        assert "threshold_only" not in combo_algos

        # 连接并启动模拟采集
        assert win.connect_source() is True
        assert len(sources_created) == 1
        src = sources_created[0]
        assert win.start_acquisition() is True

        # 自动校准已删除，模板模式需要手动点“校准分选”
        assert win.auto_threshold_check.isChecked() is False
        assert win.threshold_spin.isEnabled() is True
        win.calibrate_btn.click()
        assert _pump_events_until(
            qapp,
            lambda: win.state.get_status_snapshot().is_calibrated,
            timeout_s=6.0,
        )
        assert win.worker.auto_threshold_values == {}

        _pump_events_until(
            qapp,
            lambda: win.state.get_channel_snapshot(0).unit_count >= 1
            and len(win.state.get_channel_snapshot(0).raw_waveforms) >= 2,
            timeout_s=3.0,
        )
        win.spike_panel._last_refresh = 0
        win.right_tabs.setCurrentWidget(win.row_view_page)  # 本用例验证行视图渲染
        win._on_ui_tick()
        qapp.processEvents()

        row0 = win.spike_panel._rows[0]
        raw_x, _raw_y = row0._raw_curve.getData()
        assert raw_x is not None and len(raw_x) > 0
        assert "单元" in row0.header.text()
        assert len(row0._panes) >= 1

        # 16 <-> 32 通道切换
        win.grid_size_combo.setCurrentIndex(win.grid_size_combo.findData(32))
        assert len(win.spike_panel.active_channels) == 32
        win.grid_size_combo.setCurrentIndex(win.grid_size_combo.findData(16))
        assert len(win.spike_panel.active_channels) == 16

        # 波形订阅固定为全通道（1024），激活通道只改变进入分选的通道。
        win.heatmap_panel.search_input.setText("0, 5, 33, 71")
        win.heatmap_panel.apply_search_query()
        assert win.worker.active_channels == [0, 5, 33, 71]
        assert src.channel_switch_history[-1] == list(range(128))
        assert win.spike_panel.active_channels == [0, 5, 33, 71]

        win.heatmap_panel.search_input.setText("A-005, A-012")
        win.heatmap_panel.apply_search_query()
        assert win.worker.active_channels == [5, 12]

        win.heatmap_panel.top16_btn.click()
        assert len(win.worker.active_channels) == 16
        win.heatmap_panel.top32_btn.click()
        assert len(win.worker.active_channels) == 32
        assert src.channel_switch_history[-1] == list(range(128))

        win.heatmap_panel.sorted_only_btn.click()
        assert len(win.spike_panel.active_channels) >= 1

        # 双击行左侧波形弹出详情对话框（2D 特征散点图 + 实时 ISI 直方图）
        win.spike_panel.channelDoubleClicked.emit(0)
        qapp.processEvents()
        assert 0 in win._detail_dialogs
        dlg = win._detail_dialogs[0]
        dlg.refresh()
        assert "实时违规率" in dlg.isi_stats_label.text()
        assert len(dlg.scatter_item.data) > 0
        dlg.close()

        win.auto_threshold_check.setChecked(False)
        win.threshold_spin.setValue(-65.0)
        assert win.worker.global_threshold_uv == -65.0

        # 运行中热切换：算法 × 模式 组合成插件名
        win.sorter_combo.setCurrentIndex(win.sorter_combo.findData("pca_kmeans"))
        snapshot = win.state.get_status_snapshot()
        assert snapshot.sorter_name == "online_kmeans"
        assert snapshot.is_calibrated is False

        win.mode_combo.setCurrentIndex(win.mode_combo.findData("multichannel"))
        assert win.state.get_status_snapshot().sorter_name == "online_kmeans_multichannel"

        win.max_clusters_spin.setValue(6)
        assert win.worker._max_clusters == 6
        assert win.state.get_status_snapshot().sorter_name == "online_kmeans_multichannel"

        win.sorter_combo.setCurrentIndex(win.sorter_combo.findData("pca_bayes"))
        assert win.state.get_status_snapshot().sorter_name == "online_bayes_multichannel"
    finally:
        win.close()
        qapp.processEvents()
        assert win.worker.is_running is False
        assert win.worker.is_connected is False


def test_clear_data_resets_to_empty_state_and_pauses(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(
        default_source="rhx",
        default_grid_size=8,
        auto_connect=False,
        source_factory=lambda key: MockDataSource(
            num_channels=1024,
            sample_rate_hz=30000.0,
            block_size=128,
            spike_prob_per_block=0.45,
            realtime=False,
        ),
    )
    try:
        assert win.connect_source() is True
        assert win.start_acquisition() is True
        assert _pump_events_until(
            qapp,
            lambda: len(win.state.get_channel_unit_counts()) > 0,
            timeout_s=5.0,
        )
        win.stop_acquisition()
        _pump_events_until(qapp, lambda: not win.worker.is_running, timeout_s=3.0)
        win._on_clear_data_clicked()
        assert win.worker.is_running is False
        assert win.worker.is_connected is True
        assert win.state.get_channel_unit_counts() == {}
        assert win.state.get_templates_map() == {}
        assert float(win.state.get_firing_rates().sum()) == 0.0
        assert "0 单元" in win.spike_panel._rows[0].header.text()
        assert win.state.get_status_snapshot().calib_message == "已清除当前数据"
        assert win.worker.global_threshold_uv == -50.0
        assert win.threshold_spin.value() == -50.0
    finally:
        win.close()
        qapp.processEvents()


def test_clear_data_keeps_manual_threshold(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", default_grid_size=8, auto_connect=False)
    try:
        assert win.auto_threshold_check.isChecked() is False
        win.threshold_spin.setValue(-80.0)
        assert win.worker.global_threshold_uv == -80.0

        win._on_clear_data_clicked()
        # 手动阈值模式下清除数据不动阈值
        assert win.worker.global_threshold_uv == -80.0
        assert win.threshold_spin.value() == -80.0
        assert "保留当前手动阈值" in win.heatmap_panel.filter_hint_label.text()
        # 手动模式下不再显示“手动阈值：-xx µV”说明文字
        assert win.auto_threshold_label.text() == ""
    finally:
        win.close()
        qapp.processEvents()


def test_clear_data_resets_auto_threshold(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", default_grid_size=8, auto_connect=False)
    try:
        win.auto_threshold_check.setChecked(True)
        assert win.worker._auto_threshold_enabled is True
        win.worker._auto_threshold_values = {0: -30.0, 1: -45.0}

        win._on_clear_data_clicked()
        # 自动阈值模式：阈值重置为初始值，并等待按新数据重新估计
        assert win.worker.auto_threshold_values == {}
        assert win.worker.global_threshold_uv == -50.0
        assert win.threshold_spin.value() == -50.0
        assert "3.5σ" in win.auto_threshold_label.text()
        assert "自动阈值已重置为初始值" in win.heatmap_panel.filter_hint_label.text()
    finally:
        win.close()
        qapp.processEvents()


def test_calibration_button_shows_done_until_clicked(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", default_grid_size=8, auto_connect=False)
    try:
        # 切到需要校准的「模板匹配（校准）」算法
        idx = win.sorter_combo.findData("template")
        assert idx >= 0
        win.sorter_combo.setCurrentIndex(idx)
        assert win.calibrate_btn.isHidden() is False

        # 校准进行中：按钮显示进度百分比
        win.state.set_calibration_status(calibrating=True, progress=40, message="收集中")
        win._on_ui_tick()
        assert win.calibrate_btn.text() == "校准中 40%"

        # 校准结束：按钮显示「校准完成」
        win.state.set_calibration_status(
            calibrating=False,
            progress=100,
            message="校准完成：已发现 3 个单元",
            is_calibrated=True,
        )
        win._on_ui_tick()
        assert win.calibrate_btn.text() == "校准完成"

        # 点击后先恢复为「校准分选」（随后才进入新一轮校准）
        win._on_calibrate_clicked()
        assert win.calibrate_btn.text() == "校准分选"
    finally:
        win.close()
        qapp.processEvents()


def test_multi_channel_tab_exists(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", default_grid_size=8, auto_connect=False)
    try:
        names = [win.right_tabs.tabText(i) for i in range(win.right_tabs.count())]
        assert "多通道视图" in names
        assert names[0] == "多通道视图"  # 多通道视图为第一个标签页
        panel = win.multi_channel_panel
        assert set(panel.stat_values) == {
            "total_channels",
            "valid_channels",
            "abnormal_channels",
            "total_spikes",
            "global_noise",
            "global_amplitude",
        }
        # 左侧统计恢复最初版本：11px 灰色名称 + 20px 加粗数值，无括号说明
        assert not hasattr(panel, "stat_descriptions")
        assert "font-size: 13px" in panel.stat_labels["valid_channels"].styleSheet()
        assert "font-size: 20px" in panel.stat_values["valid_channels"].styleSheet()
        win.right_tabs.setCurrentWidget(panel)
        panel.refresh_from_state(win.state, now=10.0)
        total = int(win.state.get_status_snapshot().total_channels)
        # 分页：每页最多 64 通道
        assert len(panel._canvas._tiles) == min(64, total)
        assert [tile["channel"] for tile in panel._canvas._tiles[:3]] == [0, 1, 2]
        assert panel.stat_values["total_channels"].text() == str(total)
    finally:
        win.close()
        qapp.processEvents()


def test_multi_channel_panel_stats_and_tiles(qapp) -> None:
    from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
    from intan_realtime_sorter.ui.multi_channel_panel import MultiChannelPanel
    from intan_realtime_sorter.ui.state import UIStateStore

    state = UIStateStore(num_channels=128, sample_rate_hz=30000.0)
    state.set_active_channels([0, 1])
    rng = np.random.default_rng(0)
    samples = rng.normal(0.0, 10.0, size=(2, 400)).astype(np.float32)
    samples[0, 200] = -100.0  # 通道 0 的阈下事件
    state.record_trace_blocks(
        [
            WaveformBlock(
                timestamp_start=0,
                sample_rate_hz=30000.0,
                channel_indices=np.array([0, 1], dtype=np.int32),
                samples_uv=samples,
            )
        ]
    )
    state.record_spike_events(
        [
            SpikeEvent(timestamp=1, channel_index=0),
            SpikeEvent(timestamp=2, channel_index=1),
            SpikeEvent(timestamp=3, channel_index=5),
        ]
    )
    # 多通道页读真实分选结果：喂一条 ch0 的 U0 snippet。
    state.record_snippets(
        [
            SpikeSnippet(
                timestamp=200,
                channel_index=0,
                waveform_uv=samples[0, 180:240].copy(),
                unit_id=0,
            )
        ]
    )

    panel = MultiChannelPanel()
    try:
        panel.refresh_from_state(state, now=10.0)
        assert "color:#000000" in panel.stat_labels["abnormal_channels"].toolTip()
        assert "color:#000000" in panel.stat_values["global_noise"].toolTip()
        assert "color:#000000" in panel.stat_labels["global_noise"].toolTip()
        assert "color:#000000" in panel.stat_labels["global_amplitude"].toolTip()
        assert "color:#000000" in panel.stat_values["global_amplitude"].toolTip()
        assert panel.stat_values["total_channels"].text() == "128"
        assert panel.stat_values["valid_channels"].text() == "2"
        assert panel.stat_values["abnormal_channels"].text() == "0"
        assert panel.stat_values["total_spikes"].text() == "3"
        assert panel.stat_values["global_noise"].text().endswith("µV")
        assert panel.stat_values["global_amplitude"].text().endswith("µV")
        tiles = panel._canvas._tiles
        # 分页：128 通道分 2 页，每页 64
        assert len(tiles) == 64
        assert panel._total_pages() == 2
        assert [tile["channel"] for tile in tiles[:3]] == [0, 1, 2]
        assert len(tiles[0]["waves"]) == 1
        # 独立视图：直接显示真实分选器给出的 unit_id（此处 U0=0）
        assert tiles[0]["waves"][0][1] == 0
        assert tiles[2]["waves"] == []
        # 翻到第 2 页：通道 64-127
        panel._next_page()
        assert panel._page == 1
        assert [tile["channel"] for tile in panel._canvas._tiles[:2]] == [64, 65]
        panel._prev_page()
        assert panel._page == 0

        # 激活通道（逐通道页的选择）变化不应影响多通道页的统计与网格
        state.set_active_channels([5, 6, 7])
        panel.refresh_from_state(state, now=20.0)
        assert panel.stat_values["valid_channels"].text() == "2"
        assert panel.stat_values["total_channels"].text() == "128"
        assert len(panel._canvas._tiles) == 64
        assert state.get_channel_trace_snapshot(0).samples_uv.size == 400

        state.clear_data()
        panel.refresh_from_state(state, now=30.0)
        assert panel.stat_values["valid_channels"].text() == "0"
        assert panel.stat_values["total_spikes"].text() == "0"
        assert panel.stat_values["global_noise"].text() == "—"
        assert panel.stat_values["global_amplitude"].text() == "—"
        assert panel._canvas._tiles[0]["waves"] == []
    finally:
        panel.close()
        qapp.processEvents()


def test_multi_channel_shows_real_unit_labels(qapp) -> None:
    from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
    from intan_realtime_sorter.ui.multi_channel_panel import MultiChannelPanel
    from intan_realtime_sorter.ui.state import UIStateStore

    state = UIStateStore(num_channels=4, sample_rate_hz=30000.0)
    samples = np.zeros((1, 400), dtype=np.float32)
    samples[0, 200] = -80.0
    state.record_trace_blocks(
        [
            WaveformBlock(
                timestamp_start=0,
                sample_rate_hz=30000.0,
                channel_indices=np.array([0], dtype=np.int32),
                samples_uv=samples,
            )
        ]
    )
    wf = samples[0, 180:240].copy()
    # 真实分选器给出的 unit_id：1=已分选单元，0=U0 未分选。
    state.record_snippets(
        [
            SpikeSnippet(timestamp=200, channel_index=0, waveform_uv=wf, unit_id=1),
            SpikeSnippet(timestamp=260, channel_index=0, waveform_uv=wf, unit_id=0),
        ]
    )
    panel = MultiChannelPanel()
    try:
        panel.refresh_from_state(state, now=10.0)
        waves = panel._canvas._tiles[0]["waves"]
        assert len(waves) == 2
        assert {uid for _, uid in waves} == {0, 1}
    finally:
        panel.close()
        qapp.processEvents()


def test_connect_button_waits_for_rhx_then_starts(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    attempts = {"n": 0}

    def factory(_key: str):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("RHX 尚未启动")
        return MockDataSource(
            num_channels=32,
            sample_rate_hz=20000.0,
            block_size=128,
            spike_prob_per_block=0.2,
            realtime=False,
        )

    win = MainWindow(
        default_source="rhx",
        default_grid_size=16,
        auto_connect=False,
        source_factory=factory,
    )
    try:
        win.show()
        win._on_acquire_clicked()
        assert win._listen_mode is True
        assert _pump_events_until(
            qapp,
            lambda: (not win._op_inflight and win.worker.is_running),
            timeout_s=10.0,
        )
        assert win.worker.is_connected is True
        assert win._listen_mode is False
        assert win.acquire_btn.text() == "断开"
    finally:
        win._on_acquire_clicked()
        win.close()
        qapp.processEvents()


def test_recv_buffer_spin_updates_configured_bytes(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", auto_connect=False)
    try:
        win.recv_buffer_spin.setValue(8.0)
        assert win._recv_buffer_bytes == 8 * 1024 * 1024
    finally:
        win.recv_buffer_spin.setValue(4.0)
        win.close()
        qapp.processEvents()


def test_recv_buffer_setting_persists_across_windows(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    first = MainWindow(default_source="rhx", auto_connect=False)
    try:
        first.recv_buffer_spin.setValue(7.0)
        first.close()
        qapp.processEvents()
        second = MainWindow(default_source="rhx", auto_connect=False)
        try:
            assert second.recv_buffer_spin.value() == 7.0
            assert second._recv_buffer_bytes == 7 * 1024 * 1024
        finally:
            second.recv_buffer_spin.setValue(4.0)
            second.close()
            qapp.processEvents()
    finally:
        first.close()
        qapp.processEvents()


def test_rx_watchdog_alerts_and_recovers(qapp, monkeypatch) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    monkeypatch.setenv("INTAN_RX_WATCHDOG", "1")

    win = MainWindow(
        default_source="rhx",
        default_grid_size=16,
        source_factory=lambda key: MockDataSource(
            num_channels=32,
            sample_rate_hz=20000.0,
            block_size=128,
            spike_prob_per_block=0.2,
            realtime=False,
        ),
    )
    try:
        win.show()
        assert win.connect_source() is True
        assert win.start_acquisition() is True
        win.worker.rx_stats = lambda: {
            "waveform_bytes": 100,
            "spike_bytes": 10,
            "waveform_age_s": 5.0,
            "spike_age_s": 5.0,
            "waveform_reader_alive": True,
            "spike_reader_alive": True,
        }
        win._check_rx_watchdog(win.state.get_status_snapshot())
        assert win._rx_alerted is True
        assert "5001" in win._toast.text() and "5002" in win._toast.text()
        win.worker.rx_stats = lambda: {
            "waveform_bytes": 200,
            "spike_bytes": 20,
            "waveform_age_s": 0.1,
            "spike_age_s": 0.1,
            "waveform_reader_alive": True,
            "spike_reader_alive": True,
        }
        win._check_rx_watchdog(win.state.get_status_snapshot())
        assert win._rx_alerted is False
        assert "恢复" in win._toast.text()
    finally:
        win.close()
        qapp.processEvents()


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


def test_channel_panel_rows_sorted_by_channel_number(qapp) -> None:
    from intan_realtime_sorter.ui.channel_spike_panel import ChannelSpikePanel

    panel = ChannelSpikePanel()
    panel.set_channels([5, 0, 3, 1])
    qapp.processEvents()
    assert panel.active_channels == [0, 1, 3, 5]
    visual = [
        panel._container_layout.itemAt(i).widget().channel_index
        for i in range(panel._container_layout.count())
        if panel._container_layout.itemAt(i).widget() is not None
    ]
    assert visual == [0, 1, 3, 5]
    panel.close()


def test_tdt_dynamic_units_and_clear_resets_windows(qapp, monkeypatch) -> None:
    from intan_realtime_sorter.ui import main_window as main_window_module
    from intan_realtime_sorter.ui.main_window import MainWindow

    # 本用例验证 TDT 页渲染；临时关闭“只渲染多通道”开关
    monkeypatch.setattr(main_window_module, "ONLY_MULTI_CHANNEL_RENDER", False)

    win = MainWindow(
        default_source="rhx",
        default_grid_size=16,
        auto_connect=False,
        source_factory=lambda key: MockDataSource(
            num_channels=1024,
            sample_rate_hz=30000.0,
            block_size=128,
            spike_prob_per_block=0.2,
            realtime=False,
        ),
    )
    try:
        win.show()
        # 先切到 TDT 页（暂停多通道独立分选），再启动采集，避免 1024 通道拖慢
        win.right_tabs.setCurrentWidget(win.snaps_panel)
        assert win.connect_source() is True
        assert win.start_acquisition() is True
        assert _pump_events_until(
            qapp,
            lambda: len(win.snaps_panel.snap_plots) > 1,
            timeout_s=10.0,
        )
        # 新建的 Snaps 小窗必须先 reparent 进网格容器再显示，不能以顶层窗口弹出。
        boxes = list(win.snaps_panel.snap_boxes.values())
        assert boxes
        assert all(
            box.parent() is win.snaps_panel.snap_container and not box.isWindow()
            for box in boxes
        )
        win._on_clear_data_clicked()
        # U0 不再常驻：清空后没有任何单元窗，只显示空状态提示
        assert win.snaps_panel.snap_plots == {}
        assert win.snaps_panel._snap_empty_label.isHidden() is False
        # 复用槽位后，清除数据也必须清掉叠加波形与特征簇的曲线数据
        panel = win.snaps_panel
        xs, _ys = panel.zoom_unsorted_curve.getData()
        assert xs is None or len(xs) == 0
        for slot in [*panel._unit_slots.values(), *panel._free_unit_slots]:
            for key in ("wave_curve", "tpl_curve", "zoom_curve", "zoom_tpl_curve"):
                cx, _cy = slot[key].getData()
                assert cx is None or len(cx) == 0
            assert len(slot["scatter"].data) == 0
        assert len(panel.pca_centers.data) == 0
    finally:
        win.close()
        qapp.processEvents()


def test_clear_data_clears_focused_trace_and_tdt_trace_plot(qapp) -> None:
    from intan_realtime_sorter.core.types import WaveformBlock
    from intan_realtime_sorter.ui.snaps_panel import TDTSnapsWorkbench
    from intan_realtime_sorter.ui.state import UIStateStore

    state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
    state.set_active_channels([0])
    block = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0], dtype=np.int32),
        samples_uv=np.linspace(-100.0, 50.0, 128, dtype=np.float32)[None, :],
    )
    state.record_trace_blocks([block])
    assert state.get_channel_trace_snapshot(0).samples_uv.size == 128

    panel = TDTSnapsWorkbench()
    try:
        panel.set_channel(0)
        panel.refresh_from_state(state, state.get_firing_rates())
        xs, _ys = panel.trace_curve.getData()
        assert xs is not None and len(xs) == 128

        state.clear_data()
        panel.reset_data()
        panel.refresh_from_state(state, state.get_firing_rates())
        assert state.get_channel_trace_snapshot(0).samples_uv.size == 0
        xs, _ys = panel.trace_curve.getData()
        assert xs is None or len(xs) == 0
    finally:
        panel.close()


def _record_four_unit_snippets(state, channel_index: int) -> None:
    from intan_realtime_sorter.core.types import SpikeSnippet

    wf = np.linspace(-80.0, 20.0, 60, dtype=np.float32)
    state.record_snippets(
        [
            SpikeSnippet(
                timestamp=1000 * i,
                channel_index=channel_index,
                waveform_uv=wf,
                unit_id=uid,
            )
            for i, uid in enumerate([0, 1, 2, 3])
        ]
    )


def test_clear_data_resets_row_unit_windows_to_single_u0(qapp) -> None:
    from intan_realtime_sorter.ui.channel_spike_panel import ChannelSpikePanel
    from intan_realtime_sorter.ui.state import UIStateStore

    state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
    state.set_active_channels([0, 1])
    _record_four_unit_snippets(state, 0)

    panel = ChannelSpikePanel()
    try:
        panel.set_channels_metadata(state.channels)
        panel.set_channels([0, 1])
        panel.refresh_from_state(state, state.get_firing_rates())
        assert sorted(panel._rows[0]._panes) == [0, 1, 2, 3]

        state.clear_data()
        panel.reset_data()
        panel.refresh_from_state(state, state.get_firing_rates())
        assert sorted(panel._rows[0]._panes) == [0]
        assert panel._rows[0]._panes[0].title.text().startswith("U0")
    finally:
        panel.close()


def test_recycled_row_drops_previous_channel_unit_windows(qapp) -> None:
    from intan_realtime_sorter.ui.channel_spike_panel import ChannelSpikePanel
    from intan_realtime_sorter.ui.state import UIStateStore

    state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
    state.set_active_channels([0])
    _record_four_unit_snippets(state, 0)

    panel = ChannelSpikePanel()
    try:
        panel.set_channels_metadata(state.channels)
        panel.set_channels([0])
        panel.refresh_from_state(state, state.get_firing_rates())
        assert sorted(panel._rows[0]._panes) == [0, 1, 2, 3]

        # 行视图会复用旧行：ch0 的 4 个单元窗不能残留到 ch5 上。
        panel.set_channels([5])
        panel.refresh_from_state(state, state.get_firing_rates())
        assert panel._rows[5].channel_index == 5
        assert sorted(panel._rows[5]._panes) == [0]
    finally:
        panel.close()


def test_tdt_combo_only_switches_its_own_display(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", default_grid_size=16, auto_connect=False)
    try:
        panel = win.snaps_panel
        # 收起按钮及其功能已删除；下拉框不可输入
        assert not hasattr(panel, "collapse_btn")
        assert not hasattr(panel, "toggle_collapsed")
        assert panel.channel_combo.isEditable() is False

        panel.refresh_from_state(win.state, win.state.get_firing_rates())
        # 下拉项 = 全部 1024 通道，独立于左侧激活集合
        assert panel.channel_combo.count() == 1024
        assert panel.channel_combo.itemData(0) == 0
        assert panel.channel_combo.itemData(1023) == 1023
        assert panel.channel_combo.currentData() == 0

        before_active = list(win.worker.active_channels)
        panel.channel_combo.setCurrentIndex(panel.channel_combo.findData(5))
        panel._on_channel_combo_activated(panel.channel_combo.currentIndex())
        assert panel.focused_channel == 5
        # 只切换本面板显示：激活通道、采集、其它面板都不动
        assert win.worker.active_channels == before_active
        assert win.spike_panel.active_channels == sorted(before_active)
        assert "Ch 005" in panel.channel_combo.currentText()

        # 选一个从未激活的通道也不会改变激活集合
        panel.channel_combo.setCurrentIndex(panel.channel_combo.findData(700))
        panel._on_channel_combo_activated(panel.channel_combo.currentIndex())
        panel.refresh_from_state(win.state, win.state.get_firing_rates())
        assert panel.focused_channel == 700
        assert win.worker.active_channels == before_active
        assert panel._snap_empty_label.isHidden() is False
        assert "未激活" in panel._snap_empty_label.text()
    finally:
        win.close()
        qapp.processEvents()


def test_tdt_display_is_not_driven_by_active_channel_changes(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", default_grid_size=16, auto_connect=False)
    try:
        panel = win.snaps_panel
        panel.refresh_from_state(win.state, win.state.get_firing_rates())
        panel.set_channel(5)

        # 模拟热图/搜索/Top-N 改激活通道：不能把 TDT 的通道带走
        win._apply_active_channels([7, 8, 9, 5])
        panel.refresh_from_state(win.state, win.state.get_firing_rates())
        assert panel.focused_channel == 5
        assert panel.channel_combo.currentData() == 5

        # 本面板的通道被移出激活列表时也不跳走，只是变成“未激活”空状态
        win._apply_active_channels([7, 8, 9])
        panel.refresh_from_state(win.state, win.state.get_firing_rates())
        assert panel.focused_channel == 5
        assert panel.channel_combo.currentData() == 5
        assert "未激活" in panel._snap_empty_label.text()
        assert panel._snap_empty_label.isHidden() is False
    finally:
        win.close()
        qapp.processEvents()


def test_tdt_u0_window_only_appears_with_unsorted_snippets(qapp) -> None:
    from intan_realtime_sorter.core.types import SpikeSnippet
    from intan_realtime_sorter.ui.snaps_panel import TDTSnapsWorkbench
    from intan_realtime_sorter.ui.state import UIStateStore

    state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
    state.set_active_channels([0])
    panel = TDTSnapsWorkbench()
    try:
        panel.refresh_from_state(state, state.get_firing_rates())
        # 无数据：没有单元窗，只有空状态提示
        assert panel.snap_plots == {}
        assert panel._snap_empty_label.isHidden() is False
        assert "等待 Spike" in panel._snap_empty_label.text()

        wf = np.linspace(-80.0, 20.0, 60, dtype=np.float32)
        state.record_snippets(
            [SpikeSnippet(timestamp=1000, channel_index=0, waveform_uv=wf, unit_id=2)]
        )
        panel.refresh_from_state(state, state.get_firing_rates())
        # 只有 U2，没有常驻的 U0
        assert sorted(panel.snap_plots) == [2]
        assert "U0" not in panel.snap_headers
        assert panel._snap_empty_label.isHidden() is True

        state.record_snippets(
            [SpikeSnippet(timestamp=2000, channel_index=0, waveform_uv=wf, unit_id=0)]
        )
        panel.refresh_from_state(state, state.get_firing_rates())
        assert sorted(panel.snap_plots) == [0, 2]
        assert panel.snap_headers[0].text().startswith("U0")
    finally:
        panel.close()


def test_artifact_rejection_checkbox_defaults_on_and_toggles(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_source="rhx", auto_connect=False)
    try:
        assert win.artifact_reject_check.isChecked() is False
        win.artifact_reject_check.setChecked(True)
        assert win.worker._reject_coincident_artifacts is True
        qapp.processEvents()
        assert win.state.get_status_snapshot().suppressed_artifact_count == 0
    finally:
        win.close()
        qapp.processEvents()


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
        assert "32 通道总览" in panel._title_label.text()
        assert panel._canvas._num_channels == 32
        assert (panel._canvas._cols, panel._canvas._rows) == (8, 4)

        ch1024 = _make_1024_channels()
        panel.set_channels_metadata(ch1024)
        assert (panel._cols, panel._rows) == (32, 32)
        assert "1024 通道总览" in panel._title_label.text()
        assert (panel._canvas._cols, panel._canvas._rows) == (32, 32)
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
