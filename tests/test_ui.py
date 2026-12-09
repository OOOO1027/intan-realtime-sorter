"""UI 纯逻辑层与 PySide6 + pyqtgraph 无头图形界面综合测试。"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.core.types import (
    ChannelConfig,
    SpikeEvent,
    SpikeSnippet,
    UnitTemplate,
)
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
    from PySide6.QtCore import QEventLoop

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_mainwindow_controls_channel_filtering_sorter_hotswap_and_render(qapp) -> None:
    from intan_realtime_sorter.sorting.catalog import ALGORITHM_CATALOG, MODE_CATALOG
    from intan_realtime_sorter.ui.main_window import MainWindow

    sources_created: list[_SpyMockSource] = []

    def factory(_key: str):
        src = _SpyMockSource(
            num_channels=1024,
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

        # 跨区搜索筛选调用 source.set_active_waveform_channels(...)
        win.heatmap_panel.search_input.setText("0, 5, 33, 142")
        win.heatmap_panel.apply_search_query()
        assert src.channel_switch_history[-1] == [0, 5, 33, 142]
        assert win.spike_panel.active_channels == [0, 5, 33, 142]

        win.heatmap_panel.search_input.setText("A-005, B-012")
        win.heatmap_panel.apply_search_query()
        assert src.channel_switch_history[-1] == [5, 140]

        win.heatmap_panel.top16_btn.click()
        assert len(src.channel_switch_history[-1]) == 16
        win.heatmap_panel.top32_btn.click()
        assert len(src.channel_switch_history[-1]) == 32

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
        first.recv_buffer_spin.setValue(6.5)
        first.close()
        qapp.processEvents()
        second = MainWindow(default_source="rhx", auto_connect=False)
        try:
            assert second.recv_buffer_spin.value() == 6.5
            assert second._recv_buffer_bytes == int(6.5 * 1024 * 1024)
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


def test_channel_tile_y_scale_modes_and_auto_fit(qapp) -> None:
    from intan_realtime_sorter.ui.channel_grid import ChannelTileWidget

    state = UIStateStore(num_channels=32, sample_rate_hz=20000.0)
    tile = ChannelTileWidget(channel_index=0)
    try:
        # 注入 ±75 µV 真实幅值范围波形，验证自适应 Y 轴紧贴波形而非固定 [-260, 140]
        t_axis = np.arange(60, dtype=np.float32) - 20.0
        wf = (-58.0 * np.exp(-0.5 * (t_axis / 2.5) ** 2) + 22.0).astype(np.float32)
        snips = [
            SpikeSnippet(
                timestamp=1000 + i * 200,
                channel_index=0,
                waveform_uv=wf.copy(),
                unit_id=1,
            )
            for i in range(20)
        ]
        state.record_snippets(snips)
        tile.set_threshold_uv(-35.0)
        tile.set_y_scale("auto")
        tile.refresh(state, rate_hz=20.0)
        y_lo, y_hi = tile.current_y_range
        assert -120.0 <= y_lo < -55.0 and 35.0 < y_hi <= 100.0

        tile.set_y_scale(100.0)
        y_lo_100, y_hi_100 = tile.current_y_range
        assert y_lo_100 < -90.0 and y_hi_100 > 90.0 and abs(y_lo_100 + y_hi_100) < 1e-3

        tile.set_y_scale("classic")
        y_lo_c, y_hi_c = tile.current_y_range
        assert y_lo_c < -240.0 and y_hi_c > 130.0
    finally:
        tile.close()


def test_raster_panel_high_rate_batched_rendering_fast(qapp) -> None:
    from intan_realtime_sorter.ui.raster_panel import JointRasterPanel

    state = UIStateStore(num_channels=32, sample_rate_hz=20000.0)
    panel = JointRasterPanel()
    try:
        snips = [
            SpikeSnippet(
                timestamp=20000 + i * 25,
                channel_index=i % 16,
                waveform_uv=np.zeros(60, dtype=np.float32),
                unit_id=(i % 3) + 1,
            )
            for i in range(3000)
        ]
        state.record_snippets(snips)

        t0 = time.perf_counter()
        panel.refresh_from_state(state, list(range(16)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 250.0
        assert len(panel._last_row_labels) >= 16
        # 第二次无变化刷新应直接命中版本号缓存跳过
        t1 = time.perf_counter()
        panel.refresh_from_state(state, list(range(16)))
        assert (time.perf_counter() - t1) * 1000.0 < 10.0
    finally:
        panel.close()


def test_worker_reports_per_block_latency() -> None:
    from intan_realtime_sorter.core.types import AcquisitionMetadata, WaveformBlock
    from intan_realtime_sorter.io.base import BaseDataSource
    from intan_realtime_sorter.ui.worker import AcquisitionWorker

    class _BatchBurstSource(BaseDataSource):
        def __init__(self) -> None:
            self._connected = False
            self._sent = False

        def connect(self) -> AcquisitionMetadata:
            self._connected = True
            return AcquisitionMetadata(sample_rate_hz=20000.0, num_channels=4, source_name="Burst")

        def disconnect(self) -> None:
            self._connected = False

        def is_connected(self) -> bool:
            return self._connected

        def start_acquisition(self) -> None:
            pass

        def stop_acquisition(self) -> None:
            pass

        def set_active_waveform_channels(self, channel_indices) -> None:
            pass

        def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
            pass

        def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
            if self._sent:
                return []
            self._sent = True
            ch = np.array([0, 1, 2, 3], dtype=np.int32)
            return [
                WaveformBlock(
                    timestamp_start=i * 128,
                    sample_rate_hz=20000.0,
                    channel_indices=ch,
                    samples_uv=np.zeros((4, 128), dtype=np.float32),
                )
                for i in range(10)
            ]

        def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
            return []

        def get_dropped_count(self) -> int:
            return 0

    state = UIStateStore(num_channels=4, sample_rate_hz=20000.0)
    worker = AcquisitionWorker(state=state, sorter_name="threshold_only")
    worker.connect(_BatchBurstSource())
    worker.start_acquisition()
    try:
        deadline = time.monotonic() + 2.0
        while (
            time.monotonic() < deadline
            and state.get_status_snapshot().last_batch_latency_ms <= 0
        ):
            time.sleep(0.01)
        snap = state.get_status_snapshot()
        assert 0.0 < snap.last_batch_latency_ms < 5.0
    finally:
        worker.disconnect()


def test_tdt_snaps_workbench_and_clean_sort_hides_u0_by_default(qapp) -> None:
    from intan_realtime_sorter.core.types import WaveformBlock
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(
        default_source="mock",
        auto_connect=False,
        auto_start=False,
    )
    try:
        state = win.state
        ch = np.arange(16, dtype=np.int32)
        samples = np.random.default_rng(7).normal(0.0, 8.0, size=(16, 128)).astype(np.float32)
        state.record_focused_trace(
            WaveformBlock(
                timestamp_start=0,
                sample_rate_hz=30000.0,
                channel_indices=ch,
                samples_uv=samples,
            )
        )

        # 未校准仅有 U0 时，Sort 图默认不重复绘制 U0 杂波，而是显示「待校准」提示
        t_axis = np.arange(60, dtype=np.float32) - 20.0
        wf_u1 = (-120.0 * np.exp(-0.5 * (t_axis / 2.8) ** 2)).astype(np.float32)
        wf_u2 = (-190.0 * np.exp(-0.5 * (t_axis / 4.5) ** 2)).astype(np.float32)
        wf_u0 = (-55.0 * np.exp(-0.5 * (t_axis / 1.5) ** 2)).astype(np.float32)

        state.record_snippets(
            [
                SpikeSnippet(
                    timestamp=100 + i * 50,
                    channel_index=0,
                    waveform_uv=wf_u0,
                    unit_id=0,
                    feature_coords=np.array([-5.0, -5.0], dtype=np.float32),
                )
                for i in range(6)
            ]
        )
        win._on_ui_tick()
        tile0 = win.channel_grid._tiles[0]
        ux, _ = tile0.unsorted_curve.getData()
        assert ux is None or len(ux) == 0

        # 注入校准模板与 Unit 1/2 脉冲后，Snaps 各独立单元框、叠加图与 PCA 簇应同步亮起
        tpls = [
            UnitTemplate(
                channel_index=0,
                unit_id=1,
                mean_waveform_uv=wf_u1,
                feature_center=np.array([10.0, 2.0], dtype=np.float32),
            ),
            UnitTemplate(
                channel_index=0,
                unit_id=2,
                mean_waveform_uv=wf_u2,
                feature_center=np.array([-10.0, 8.0], dtype=np.float32),
            ),
        ]
        state.set_templates(tpls, is_calibrated=True)
        state.record_snippets(
            [
                SpikeSnippet(
                    timestamp=1000 + i * 80,
                    channel_index=0,
                    waveform_uv=wf_u1 if i % 2 == 0 else wf_u2,
                    unit_id=1 if i % 2 == 0 else 2,
                    feature_coords=np.array(
                        [10.0, 2.0] if i % 2 == 0 else [-10.0, 8.0], dtype=np.float32
                    ),
                )
                for i in range(12)
            ]
        )
        win._on_ui_tick()

        u1_x, _ = win.snaps_panel.snap_wave_curves[1].getData()
        u2_x, _ = win.snaps_panel.snap_wave_curves[2].getData()
        trace_x, _ = win.snaps_panel.trace_curve.getData()
        assert u1_x is not None and len(u1_x) > 0
        assert u2_x is not None and len(u2_x) > 0
        assert trace_x is not None and len(trace_x) > 0
        assert "Unit 1 (6)" in win.snaps_panel.snap_headers[1].text()
        assert "Unit 2 (6)" in win.snaps_panel.snap_headers[2].text()

        # 切换 TDT 单格彩色Sort 模式与点击切换聚焦通道
        tdt_idx = win.display_mode_combo.findData("tdt")
        assert tdt_idx >= 0
        win.display_mode_combo.setCurrentIndex(tdt_idx)
        assert tile0.display_mode == "tdt"

        win.channel_grid.channelSelected.emit(3)
        assert win.state.focused_channel == 3
        assert win.snaps_panel.focused_channel == 3
    finally:
        win.close()
        qapp.processEvents()


def test_heatmap_64ch_narrow_panel_all_64_cells_visible_and_clickable(qapp) -> None:
    from PySide6.QtCore import QPointF

    from intan_realtime_sorter.ui.heatmap_panel import HeatmapOverviewPanel

    panel = HeatmapOverviewPanel()
    try:
        channels = _make_1024_channels()[:64]
        panel.set_channels_metadata(channels)
        panel.resize(320, 620)
        panel.show()
        qapp.processEvents()

        x_rng, y_rng = panel._plot.viewRange()
        assert x_rng[0] <= 0.05 and x_rng[1] >= 7.95, f"X 视口裁切：{x_rng}"
        assert y_rng[0] <= 0.05 and y_rng[1] >= 7.95, f"Y 视口裁切：{y_rng}"

        resolved: list[int] = []
        for ch in range(64):
            col = ch % 8
            row = ch // 8
            scene_pt = panel._plot.vb.mapViewToScene(QPointF(col + 0.5, row + 0.5))
            hit = panel._channel_from_scene_pos(scene_pt)
            assert hit == ch, f"格子 ({row}, {col}) 应命中 Ch {ch}，实际={hit}"
            resolved.append(hit)
        assert len(set(resolved)) == 64
    finally:
        panel.close()
        qapp.processEvents()


def test_calib_progress_compact_format_and_artifact_toggle(qapp) -> None:
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(
        default_source="mock",
        default_sorter="pca_gmm_online",
        default_grid_size=16,
        auto_connect=False,
        auto_start=False,
    )
    try:
        win.show()
        qapp.processEvents()

        # 校准进度条采用紧凑格式，不因最大宽度 220px 被截断，完整文案写入 Tooltip
        full_msg = "校准完成：已发现 93 个单元（32 通道）"
        tpls = [
            UnitTemplate(
                channel_index=ch,
                unit_id=1,
                mean_waveform_uv=np.zeros(60, dtype=np.float32),
            )
            for ch in range(32)
        ]
        win.state.set_templates(tpls, is_calibrated=True)
        win.state.set_calibration_status(
            calibrating=False, progress=100, message=full_msg, is_calibrated=True
        )
        win.state.set_suppressed_artifact_count(18)
        win._on_ui_tick()

        fmt = win.calib_progress.format()
        assert len(fmt) <= 18
        assert "32U/32Ch" in fmt
        assert win.calib_progress.toolTip() == full_msg
        assert "已屏蔽伪迹: 18" in win.calib_status_label.text()

        # 伪迹抑制复选框默认开启，切换后实时同步分选器状态
        assert win.artifact_reject_check.isChecked() is True
        assert win.worker._sorter._reject_coincident_artifacts is True
        win.artifact_reject_check.setChecked(False)
        assert win.worker._sorter._reject_coincident_artifacts is False
        win.artifact_reject_check.setChecked(True)
        assert win.worker._sorter._reject_coincident_artifacts is True
    finally:
        win.close()
        qapp.processEvents()


def test_heatmap_click_syncs_snaps_focus_and_calibrated_empty_shows_no_unit(qapp) -> None:
    from PySide6.QtCore import QPointF, Qt

    from intan_realtime_sorter.core.types import AcquisitionMetadata
    from intan_realtime_sorter.ui.main_window import MainWindow

    class _DummyClickEvent:
        def __init__(self, scene_pos) -> None:
            self._pos = scene_pos

        def button(self):
            return Qt.MouseButton.LeftButton

        def scenePos(self):  # noqa: N802
            return self._pos

        def modifiers(self):
            return Qt.KeyboardModifier.NoModifier

    win = MainWindow(
        default_source="mock",
        default_sorter="pca_gmm_online",
        default_grid_size=32,
        auto_connect=False,
        auto_start=False,
    )
    try:
        channels = _make_1024_channels()[:64]
        win.state.set_metadata(
            AcquisitionMetadata(
                sample_rate_hz=30000.0,
                num_channels=64,
                channels=channels,
                source_name="Test64",
            )
        )
        win.heatmap_panel.set_channels_metadata(channels)
        win.channel_grid.set_channels_metadata(channels)
        win.resize(1360, 840)
        win.show()
        qapp.processEvents()

        # 未校准时零单元小窗提示「待校准」
        assert win.channel_grid._tiles[1]._empty_sort_text.toPlainText() == "待校准"

        # 校准完成后有模板但当前通道未建出模板（零单元）应显示「无单元」
        tpls = [
            UnitTemplate(
                channel_index=0,
                unit_id=1,
                mean_waveform_uv=np.zeros(60, dtype=np.float32),
            )
        ]
        win.state.set_templates(tpls, is_calibrated=True)
        win.state.set_calibration_status(
            calibrating=False,
            progress=100,
            message="校准完成：已发现 1 个单元（1 通道）",
            is_calibrated=True,
        )
        win._on_ui_tick()
        assert win.channel_grid._tiles[1]._empty_sort_text.toPlainText() == "无单元"

        # 单击热图任意电极（0, 7, 56, 63）时，Snaps 聚焦应直接同步至该电极而非停留在组首
        for ch in (0, 7, 56, 63):
            col, row = ch % 8, ch // 8
            scene_pt = win.heatmap_panel._plot.vb.mapViewToScene(QPointF(col + 0.5, row + 0.5))
            win.heatmap_panel._on_scene_clicked(_DummyClickEvent(scene_pt))
            assert win.state.focused_channel == ch
            assert win.snaps_panel.focused_channel == ch
    finally:
        win.close()
        qapp.processEvents()


def test_channel_grid_skips_offscreen_tiles_and_repaints_on_scroll(qapp) -> None:
    from intan_realtime_sorter.ui.channel_grid import ChannelComparisonGrid

    state = UIStateStore(num_channels=64, sample_rate_hz=30000.0)
    grid = ChannelComparisonGrid()
    try:
        grid.set_channels(list(range(32)))
        grid.resize(840, 320)
        grid.show()
        qapp.processEvents()

        assert grid.verticalScrollBar().maximum() > 0

        wf = np.full(60, -80.0, dtype=np.float32)
        state.record_snippets(
            [
                SpikeSnippet(timestamp=100 + ch * 10, channel_index=ch, waveform_uv=wf, unit_id=0)
                for ch in range(32)
            ]
        )
        rates = np.zeros(64, dtype=np.float32)
        grid.refresh_from_state(state, rates)

        top_x, _ = grid._tiles[0].raw_curve.getData()
        bottom_x, _ = grid._tiles[31].raw_curve.getData()
        assert top_x is not None and len(top_x) > 0
        assert bottom_x is None or len(bottom_x) == 0, "视口外第 31 通道小窗应被跳过绘制"

        # 滚动到底部后应立即补绘原视口外通道
        grid.verticalScrollBar().setValue(grid.verticalScrollBar().maximum())
        qapp.processEvents()
        bottom_after_x, _ = grid._tiles[31].raw_curve.getData()
        assert bottom_after_x is not None and len(bottom_after_x) > 0
    finally:
        grid.close()
        qapp.processEvents()
