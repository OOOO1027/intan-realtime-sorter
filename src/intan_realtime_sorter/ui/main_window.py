"""PySide6 + pyqtgraph 两级联动多通道实时分选监控主窗口。"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..io import BaseDataSource, RHXClient
from ..sorting import list_sorters
from ..sorting.catalog import (
    ALGORITHM_CATALOG,
    MODE_CATALOG,
    algorithm_requires_calibration,
    describe_plugin,
    plugin_name_for,
)
from .app_settings import load_settings, save_settings, settings_path
from .channel_detail_dialog import ChannelDetailDialog
from .channel_spike_panel import ChannelSpikePanel
from .heatmap_panel import HeatmapOverviewPanel
from .state import (
    UIStateStore,
    select_sorted_channels,
    select_top_active_channels,
)
from .theme import (
    ACCENT_DANGER,
    ACCENT_PRIMARY,
    ACCENT_SUCCESS,
    ACCENT_WARNING,
    BORDER_COLOR,
    TEXT_MUTED,
    build_dark_stylesheet,
)
from .worker import AcquisitionWorker


def _default_source_factory(source_key: str) -> BaseDataSource:
    if source_key == "rhx":
        return RHXClient()
    raise ValueError(f"未知数据源类型：{source_key}")


class MainWindow(QMainWindow):
    connect_finished = Signal(int, bool, object, str)
    disconnect_finished = Signal(int, bool, str)

    """Intan 1024 通道两级联动实时分选监控主窗口。"""

    def __init__(
        self,
        default_source: str = "rhx",
        default_sorter: str = "online_gmm",
        default_grid_size: int = 16,
        auto_connect: bool = False,
        auto_start: bool = False,
        source_factory: Callable[[str], BaseDataSource] | None = None,
        calib_duration_s: float = 2.5,
        max_clusters: int = 4,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._source_factory = source_factory or _default_source_factory
        self._calib_duration_s = float(calib_duration_s)
        self._grid_size = 32 if int(default_grid_size) == 32 else 16
        self._state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
        self._state.set_active_channels(list(range(self._grid_size)))
        self._max_clusters = max(1, int(max_clusters))

        available_sorters = list_sorters()
        registered_names = {item["name"] for item in available_sorters}
        if default_sorter in registered_names:
            initial_algorithm, initial_mode = describe_plugin(default_sorter)
        else:
            initial_algorithm, initial_mode = (
                ALGORITHM_CATALOG[0]["key"],
                MODE_CATALOG[0][0],
            )
        self._algorithm_key = initial_algorithm
        self._mode = initial_mode
        initial_sorter = plugin_name_for(initial_algorithm, initial_mode)
        self._worker = AcquisitionWorker(
            state=self._state,
            sorter_name=initial_sorter,
            global_threshold_uv=-50.0,
            max_clusters=self._max_clusters,
        )

        self._detail_dialogs: dict[int, ChannelDetailDialog] = {}
        self._last_tick_t: float | None = None
        self._fps_ema: float = 0.0
        self._last_calibrating = False
        self._last_heatmap_t = 0.0
        self._manual_threshold_uv = -50.0
        self._listen_mode = False
        self._op_inflight = False
        self._op_generation = 0
        self._op_label = ""
        self._rx_alerted = False
        self._rx_watchdog_enabled = os.environ.get("INTAN_RX_WATCHDOG") == "1"
        self._rx_monitor_stop = threading.Event()
        self._rx_monitor_thread: threading.Thread | None = None
        self._settings = load_settings()
        try:
            recv_mb = float(self._settings.get("recv_buffer_mb", 4.0))
        except (TypeError, ValueError):
            recv_mb = 4.0
        recv_mb = min(16.0, max(0.25, recv_mb))
        self._recv_buffer_bytes = int(round(recv_mb * 1024 * 1024))

        self.setWindowTitle("Intan 1024 通道实时 Spike 分选监控系统")
        self.resize(1360, 840)
        self.setStyleSheet(build_dark_stylesheet())

        self._setup_ui(default_source)

        self._toast = QLabel(self)
        self._toast.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._toast.setAlignment(Qt.AlignCenter)
        self._toast.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._toast.hide)

        self._listen_timer = QTimer(self)
        self._listen_timer.setInterval(1000)
        self._listen_timer.timeout.connect(self._try_listen_and_start)
        self.connect_finished.connect(self._on_connect_finished)
        self.disconnect_finished.connect(self._on_disconnect_finished)

        self._sync_controls_state()

        # 非堆叠单次重装精准定时器（目标 ~33 FPS），避免 Windows 事件循环回调堆积
        self._ui_timer = QTimer(self)
        self._ui_timer.setSingleShot(True)
        self._ui_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._ui_timer.timeout.connect(self._on_timer_timeout)
        self._ui_timer.start(int(self._ui_target_interval_ms))

        self._update_calibration_controls()

        if auto_connect:
            self.connect_source()
            if auto_start and self._worker.is_connected:
                self.start_acquisition()

    @property
    def state(self) -> UIStateStore:
        return self._state

    @property
    def worker(self) -> AcquisitionWorker:
        return self._worker

    def _setup_ui(self, default_source: str) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 6)
        root_layout.setSpacing(8)

        # 1. 顶部双行控制栏（避免单行过宽导致右侧裁剪）
        control_bar = QFrame()
        control_bar.setObjectName("ControlBar")
        ctrl_vbox = QVBoxLayout(control_bar)
        ctrl_vbox.setContentsMargins(8, 6, 8, 6)
        ctrl_vbox.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("数据源："))
        self.source_combo = QComboBox()
        self.source_combo.addItem("RHXClient（Intan RHX TCP）", "rhx")
        if default_source == "rhd":
            self.source_combo.addItem("RHDReplay（本地 .rhd 回放）", "rhd")
        src_idx = self.source_combo.findData(default_source)
        if src_idx >= 0:
            self.source_combo.setCurrentIndex(src_idx)
        row1.addWidget(self.source_combo)

        row1.addWidget(QLabel("缓冲区："))
        self.recv_buffer_spin = QDoubleSpinBox()
        self.recv_buffer_spin.setRange(0.25, 16.0)
        self.recv_buffer_spin.setSingleStep(0.5)
        self.recv_buffer_spin.setDecimals(2)
        self.recv_buffer_spin.setValue(self._recv_buffer_bytes / (1024 * 1024))
        self.recv_buffer_spin.setSuffix(" MB")
        self.recv_buffer_spin.setMaximumWidth(96)
        self.recv_buffer_spin.setToolTip("RHX TCP 接收缓冲区；连接前修改会在下次连接生效")
        self.recv_buffer_spin.valueChanged.connect(self._on_recv_buffer_changed)
        row1.addWidget(self.recv_buffer_spin)

        self.acquire_btn = QPushButton("连接")
        self.acquire_btn.setObjectName("PrimaryButton")
        self.acquire_btn.setToolTip("未连接时点击连接并开始采集；采集中点击断开并停止")
        self.acquire_btn.clicked.connect(self._on_acquire_clicked)
        row1.addWidget(self.acquire_btn)

        self.clear_btn = QPushButton("清除数据")
        self.clear_btn.setToolTip(
            "清空当前已累积的 Spike、模板、发放率与模型，回到无数据状态（不影响连接和采集）"
        )
        self.clear_btn.clicked.connect(self._on_clear_data_clicked)
        row1.addWidget(self.clear_btn)

        row1.addWidget(self._make_vsep())

        row1.addWidget(QLabel("分选算法："))
        self.sorter_combo = QComboBox()
        for item in ALGORITHM_CATALOG:
            self.sorter_combo.addItem(item["label"], item["key"])
        sorter_idx = self.sorter_combo.findData(self._algorithm_key)
        if sorter_idx >= 0:
            self.sorter_combo.setCurrentIndex(sorter_idx)
        self.sorter_combo.currentIndexChanged.connect(self._on_sorter_changed)
        row1.addWidget(self.sorter_combo)

        row1.addWidget(QLabel("模式："))
        self.mode_combo = QComboBox()
        for key, label in MODE_CATALOG:
            self.mode_combo.addItem(label, key)
        mode_idx = self.mode_combo.findData(self._mode)
        if mode_idx >= 0:
            self.mode_combo.setCurrentIndex(mode_idx)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        row1.addWidget(self.mode_combo)

        self.max_clusters_label = QLabel("最大聚类数：")
        row1.addWidget(self.max_clusters_label)
        self.max_clusters_spin = QSpinBox()
        self.max_clusters_spin.setRange(1, 8)
        self.max_clusters_spin.setValue(self._max_clusters)
        self.max_clusters_spin.setToolTip(
            "每通道（多通道模式为每组）最多聚出的单元数；K-means 用它作为 K 的上限"
        )
        self.max_clusters_spin.valueChanged.connect(self._on_max_clusters_changed)
        row1.addWidget(self.max_clusters_spin)

        self.calibrate_btn = QPushButton("校准分选")
        self.calibrate_btn.setObjectName("CalibrateButton")
        self.calibrate_btn.clicked.connect(self._on_calibrate_clicked)
        row1.addWidget(self.calibrate_btn)

        self.calib_duration_combo = QComboBox()
        self.calib_duration_combo.addItem("2.5 秒", 2.5)
        self.calib_duration_combo.addItem("5 秒", 5.0)
        self.calib_duration_combo.addItem("10 秒", 10.0)
        self.calib_duration_combo.currentIndexChanged.connect(self._on_calib_duration_changed)
        row1.addWidget(self.calib_duration_combo)

        self.calib_progress = QProgressBar()
        self.calib_progress.setRange(0, 100)
        self.calib_progress.setValue(0)
        self.calib_progress.setMinimumWidth(140)
        self.calib_progress.setMaximumWidth(220)
        self.calib_progress.setFormat("%p%")
        self.calib_progress.setVisible(False)
        row1.addWidget(self.calib_progress)
        row1.addStretch(1)
        ctrl_vbox.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel("阈值："))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(-500.0, -5.0)
        self.threshold_spin.setSingleStep(5.0)
        self.threshold_spin.setDecimals(1)
        self.threshold_spin.setValue(-50.0)
        self.threshold_spin.setSuffix(" µV")
        self.threshold_spin.valueChanged.connect(self._on_threshold_changed)
        row2.addWidget(self.threshold_spin)

        self.auto_threshold_check = QCheckBox("自动阈值")
        self.auto_threshold_check.setChecked(False)
        self.auto_threshold_check.setToolTip(
            "按每个通道的噪声（MAD，3.5σ）自动设置检波阈值；关闭后使用上方手动阈值"
        )
        self.auto_threshold_check.toggled.connect(self._on_auto_threshold_toggled)
        row2.addWidget(self.auto_threshold_check)

        self.auto_threshold_label = QLabel("手动阈值：-50 µV")
        self.auto_threshold_label.setObjectName("MutedLabel")
        row2.addWidget(self.auto_threshold_label)
        self.threshold_spin.setEnabled(not self.auto_threshold_check.isChecked())

        self.show_unsorted_check = QCheckBox("Sort含离群U0")
        self.show_unsorted_check.setChecked(False)
        self.show_unsorted_check.toggled.connect(self._on_show_unsorted_toggled)
        row2.addWidget(self.show_unsorted_check)

        self.artifact_reject_check = QCheckBox("抑制同步伪迹")
        self.artifact_reject_check.setChecked(True)
        self.artifact_reject_check.setToolTip(
            "默认开启：屏蔽 ±0.3 ms 内跨越 ≥50% 观测通道（至少 8 通道）的同步电刺激/共模伪迹"
        )
        self.artifact_reject_check.toggled.connect(self._on_artifact_rejection_toggled)
        row2.addWidget(self.artifact_reject_check)

        row2.addWidget(QLabel("网格通道："))
        self.grid_size_combo = QComboBox()
        self.grid_size_combo.addItem("16 通道", 16)
        self.grid_size_combo.addItem("32 通道", 32)
        grid_idx = self.grid_size_combo.findData(self._grid_size)
        if grid_idx >= 0:
            self.grid_size_combo.setCurrentIndex(grid_idx)
        self.grid_size_combo.currentIndexChanged.connect(self._on_grid_size_changed)
        row2.addWidget(self.grid_size_combo)

        row2.addWidget(QLabel("Y 轴："))
        self.yscale_combo = QComboBox()
        self.yscale_combo.addItem("自动适应", "auto")
        self.yscale_combo.addItem("±100 µV", 100.0)
        self.yscale_combo.addItem("±200 µV", 200.0)
        self.yscale_combo.addItem("±400 µV", 400.0)
        self.yscale_combo.addItem("经典 (-260~140)", "classic")
        self.yscale_combo.currentIndexChanged.connect(self._on_y_scale_changed)
        row2.addWidget(self.yscale_combo)

        row2.addWidget(self._make_vsep())
        legend_label = QLabel(
            "图例：灰白=原始波形  彩色=分选单元  白线=均值模板  双击行左侧波形=2D聚类与ISI详情"
        )
        legend_label.setObjectName("MutedLabel")
        row2.addWidget(legend_label)
        row2.addStretch(1)
        ctrl_vbox.addLayout(row2)
        root_layout.addWidget(control_bar)

        # 2. 主体两级联动分割区
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.heatmap_panel = HeatmapOverviewPanel()
        self.heatmap_panel.setMinimumWidth(200)
        self.heatmap_panel.setMaximumWidth(280)
        self.heatmap_panel.set_channels_metadata(self._state.channels)
        self.heatmap_panel.set_grid_size(self._grid_size)
        self.heatmap_panel.channelsSelected.connect(self._apply_active_channels)
        self.heatmap_panel.channelClicked.connect(self._select_focused_channel)
        self.heatmap_panel.topNRequested.connect(self._on_top_n_requested)
        self.heatmap_panel.sortedOnlyRequested.connect(self._on_sorted_only_requested)
        self.heatmap_panel.resetChannelsRequested.connect(self._on_reset_channels_requested)
        main_splitter.addWidget(self.heatmap_panel)

        self.spike_panel = ChannelSpikePanel()
        self.spike_panel.set_channels_metadata(self._state.channels)
        self.spike_panel.set_channels(self._state.get_active_channels())
        self.spike_panel.channelDoubleClicked.connect(self._open_channel_detail)
        main_splitter.addWidget(self.spike_panel)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 3)
        main_splitter.setSizes([220, 1120])
        root_layout.addWidget(main_splitter, stretch=1)

        # 3. 底部状态栏
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.fps_label = QLabel("UI 刷新: 0.0 FPS")
        self.latency_label = QLabel("分选延迟: 0.00 ms")
        self.dropped_label = QLabel("丢帧数: 0")
        self.active_ch_label = QLabel(f"激活通道: {self._grid_size} / 1024")
        self.calib_status_label = QLabel("校准状态: 未校准")

        for widget in (
            self.fps_label,
            self.latency_label,
            self.dropped_label,
            self.active_ch_label,
            self.calib_status_label,
        ):
            status_bar.addPermanentWidget(widget)

    @staticmethod
    def _make_vsep() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet(f"color: {BORDER_COLOR};")
        return sep

    def _report_error(self, title: str, message: str, show_popup: bool = True) -> None:
        self._state.set_error(message)
        self.heatmap_panel.set_filter_hint(message, is_error=True)
        self.calib_status_label.setText(f"状态提示: {message}")
        self.calib_status_label.setStyleSheet(f"color: {ACCENT_DANGER};")
        if show_popup and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QMessageBox.warning(self, title, message)

    def connect_source(self, silent: bool = False) -> bool:
        """连接当前选中的数据源。"""
        source_key = str(self.source_combo.currentData() or "rhx")
        try:
            source = self._source_factory(source_key)
            if hasattr(source, "set_recv_buffer_bytes"):
                source.set_recv_buffer_bytes(self._recv_buffer_bytes)
            meta = self._worker.connect(source)
        except NotImplementedError as exc:
            self._report_error("数据源暂未实现", str(exc), show_popup=not silent)
            self._sync_controls_state()
            return False
        except Exception as exc:
            self._report_error(
                "连接数据源失败", f"无法连接 {source_key}：{exc}", show_popup=not silent
            )
            self._sync_controls_state()
            return False

        self.setWindowTitle(f"Intan {meta.num_channels} 通道实时 Spike 分选监控系统")
        self.heatmap_panel.set_channels_metadata(meta.channels)
        self.spike_panel.set_channels_metadata(meta.channels)
        self._apply_active_channels(self._worker.active_channels[: self._grid_size])
        self.heatmap_panel.set_filter_hint(
            f"已连接 {meta.source_name}（{meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz）"
        )
        self._start_rx_monitor()
        self._show_toast(f"已连接 {meta.source_name}（{meta.num_channels} 通道）")
        self._sync_controls_state()
        return True

    def _start_rx_monitor(self) -> None:
        # 逐秒 RX 速率日志仅用于开发诊断；release 默认不产生该日志。
        if os.environ.get("INTAN_RX_LOG") != "1":
            return
        if self._rx_monitor_thread is not None and self._rx_monitor_thread.is_alive():
            return
        self._rx_monitor_stop.clear()
        self._rx_monitor_thread = threading.Thread(
            target=self._rx_monitor_loop, name="RXRateMonitor", daemon=True
        )
        self._rx_monitor_thread.start()

    def _stop_rx_monitor(self) -> None:
        self._rx_monitor_stop.set()
        thread = self._rx_monitor_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._rx_monitor_thread = None

    def _rx_monitor_loop(self) -> None:
        """每秒记录 RX 速率，用于判断 SW buffer 满之前 readers 是否已掉速。"""
        last_t = time.monotonic()
        prev = self._worker.rx_stats()
        prev_playback = self._worker.playback_seconds()
        while not self._rx_monitor_stop.wait(1.0):
            now = time.monotonic()
            stats = self._worker.rx_stats()
            if not stats:
                continue
            dt = max(1e-3, now - last_t)
            playback = self._worker.playback_seconds()
            playback_rate = (
                (playback - prev_playback) / dt
                if playback >= 0.0 and prev_playback >= 0.0
                else -1.0
            )
            prev_playback = playback
            wf_bytes = int(stats.get("waveform_bytes", 0))
            sp_bytes = int(stats.get("spike_bytes", 0))
            wf_rate = (wf_bytes - int(prev.get("waveform_bytes", 0))) / dt
            sp_rate = (sp_bytes - int(prev.get("spike_bytes", 0))) / dt
            expected = len(self._worker.active_channels) * float(
                self._state.sample_rate_hz
            ) * 2.0
            record = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "waveform_Bps": round(wf_rate, 1),
                "expected_Bps": round(expected, 1),
                "ratio": round(wf_rate / expected, 3) if expected > 0 else -1.0,
                "spike_Bps": round(sp_rate, 1),
                "playback_s": round(playback, 2),
                "playback_rate": round(playback_rate, 3),
                "waveform_age_s": round(float(stats.get("waveform_age_s", -1)), 2),
                "spike_age_s": round(float(stats.get("spike_age_s", -1)), 2),
                "waveform_loop_age_s": round(float(stats.get("waveform_loop_age_s", -1)), 2),
                "spike_loop_age_s": round(float(stats.get("spike_loop_age_s", -1)), 2),
                "waveform_reader_alive": bool(stats.get("waveform_reader_alive")),
                "spike_reader_alive": bool(stats.get("spike_reader_alive")),
                "waveform_raw_queue": int(stats.get("waveform_raw_queue", 0)),
                "spike_raw_queue": int(stats.get("spike_raw_queue", 0)),
                "waveform_ring": int(stats.get("waveform_ring", 0)),
                "spike_ring": int(stats.get("spike_ring", 0)),
            }
            path = settings_path().parent / "rx_stream.log"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError:
                pass
            last_t = now
            prev = stats

    def disconnect_source(self) -> None:
        self._stop_rx_monitor()
        self._listen_mode = False
        self._listen_timer.stop()
        self._worker.disconnect()
        self._worker.auto_threshold_values.clear()
        self._refresh_auto_threshold_label()
        self.heatmap_panel.set_filter_hint("已断开数据源连接")
        self._show_toast("已断开数据源连接")
        self._sync_controls_state()

    def start_acquisition(self, silent: bool = False) -> bool:
        try:
            self._worker.start_acquisition()
        except Exception as exc:
            self._report_error("启动采集失败", str(exc), show_popup=not silent)
            self._sync_controls_state()
            return False
        self._sync_controls_state()
        return True

    def stop_acquisition(self) -> None:
        self._worker.stop_acquisition()
        self._sync_controls_state()

    def _on_acquire_clicked(self) -> None:
        """两态按钮：未连接 -> 后台连接并采集；采集中 -> 后台断开。"""
        if self._op_inflight:
            return
        if self._worker.is_running or self._listen_mode:
            self._listen_mode = False
            self._listen_timer.stop()
            self._start_disconnect_task()
            return
        self._listen_mode = True
        self._sync_controls_state()
        self._start_connect_task()

    def _begin_op(self, label: str) -> int:
        self._op_generation += 1
        self._op_inflight = True
        self._op_label = label
        self.acquire_btn.setEnabled(False)
        self.acquire_btn.setText(label)
        return self._op_generation

    def _start_connect_task(self) -> None:
        if self._op_inflight:
            return
        source_key = str(self.source_combo.currentData() or "rhx")
        buffer_bytes = int(self._recv_buffer_bytes)
        gen = self._begin_op("连接中…")
        threading.Thread(
            target=self._connect_worker,
            args=(gen, source_key, buffer_bytes),
            name="RHXConnectTask",
            daemon=True,
        ).start()

    def _connect_worker(self, gen: int, source_key: str, buffer_bytes: int) -> None:
        """后台执行连接 + 启动采集；不触碰任何 Qt 控件。"""
        meta = None
        error = ""
        try:
            source = self._source_factory(source_key)
            if hasattr(source, "set_recv_buffer_bytes"):
                source.set_recv_buffer_bytes(buffer_bytes)
            meta = self._worker.connect(source)
            self._worker.start_acquisition()
        except Exception as exc:
            error = str(exc)
            try:
                self._worker.disconnect()
            except Exception:
                pass
        self.connect_finished.emit(gen, meta is not None, meta, error)

    def _start_disconnect_task(self) -> None:
        if self._op_inflight:
            return
        gen = self._begin_op("断开中…")
        threading.Thread(
            target=self._disconnect_worker, args=(gen,), name="RHXDisconnectTask", daemon=True
        ).start()

    def _disconnect_worker(self, gen: int) -> None:
        error = ""
        try:
            self._worker.disconnect()
            self._stop_rx_monitor()
        except Exception as exc:
            error = str(exc)
        self.disconnect_finished.emit(gen, not error, error)

    def _on_connect_finished(self, gen: int, ok: bool, meta: object, message: str) -> None:
        if gen != self._op_generation:
            return
        self._op_inflight = False
        self.acquire_btn.setEnabled(True)
        if not ok or meta is None:
            self.heatmap_panel.set_filter_hint(
                f"未检测到 Intan RHX，正在等待其启动并开启 TCP…（{message}）"
            )
            if self._listen_mode:
                self._listen_timer.start(1000)
            self._sync_controls_state()
            return
        self._listen_mode = False
        self._listen_timer.stop()
        self.setWindowTitle(f"Intan {meta.num_channels} 通道实时 Spike 分选监控系统")
        self.heatmap_panel.set_channels_metadata(meta.channels)
        self.spike_panel.set_channels_metadata(meta.channels)
        self._apply_active_channels(self._worker.active_channels[: self._grid_size])
        self._start_rx_monitor()
        self.heatmap_panel.set_filter_hint(
            f"已连接 {meta.source_name}（{meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz）"
        )
        self._show_toast(f"已连接 {meta.source_name}（{meta.num_channels} 通道）")
        self._sync_controls_state()

    def _on_disconnect_finished(self, gen: int, ok: bool, message: str) -> None:
        if gen != self._op_generation:
            return
        self._op_inflight = False
        self.acquire_btn.setEnabled(True)
        self._listen_mode = False
        self._listen_timer.stop()
        self._worker.auto_threshold_values.clear()
        self._refresh_auto_threshold_label()
        self.heatmap_panel.set_filter_hint("已断开数据源连接")
        self._show_toast("已断开数据源连接" if ok else f"断开时出现异常：{message}")
        self._sync_controls_state()

    def _try_listen_and_start(self) -> None:
        """定时器只负责发起后台连接任务，绝不在 UI 线程做网络重试。"""
        if not self._listen_mode or self._op_inflight:
            return
        self._start_connect_task()

    def _current_plugin_name(self) -> str:
        return plugin_name_for(self._algorithm_key, self._mode)

    def _current_requires_calibration(self) -> bool:
        return algorithm_requires_calibration(self._algorithm_key)

    def _update_algorithm_controls(self) -> None:
        """最大聚类数只对 K-means 有意义（K 的上限），其余算法自动选簇。"""
        show_max_clusters = self._algorithm_key == "pca_kmeans"
        self.max_clusters_label.setVisible(show_max_clusters)
        self.max_clusters_spin.setVisible(show_max_clusters)

    def _update_calibration_controls(self) -> None:
        requires = self._current_requires_calibration()
        self.calibrate_btn.setVisible(requires)
        self._update_algorithm_controls()
        self.calib_progress.setVisible(
            requires and self._state.get_status_snapshot().calibrating
        )

    def _apply_sorter_selection(self) -> None:
        plugin = self._current_plugin_name()
        try:
            self._worker.switch_sorter(plugin, max_units=self._max_clusters)
        except Exception as exc:
            self._report_error("切换分选算法失败", str(exc))
            return
        mode_text = dict(MODE_CATALOG).get(self._mode, self._mode)
        algorithm_text = next(
            (item["label"] for item in ALGORITHM_CATALOG if item["key"] == self._algorithm_key),
            plugin,
        )
        self.heatmap_panel.set_filter_hint(
            f"已切换算法：{algorithm_text} / {mode_text}（最大聚类数 {self._max_clusters}）"
        )
        self._refresh_open_dialogs()
        self._update_calibration_controls()

    def _on_sorter_changed(self) -> None:
        self._algorithm_key = str(self.sorter_combo.currentData() or "pca_gmm")
        self._apply_sorter_selection()

    def _on_mode_changed(self) -> None:
        self._mode = str(self.mode_combo.currentData() or "single")
        self._apply_sorter_selection()

    def _on_max_clusters_changed(self, value: int) -> None:
        self._max_clusters = max(1, int(value))
        self._worker.set_max_clusters(self._max_clusters)
        self.heatmap_panel.set_filter_hint(
            f"最大聚类数已设为 {self._max_clusters}；模板模式请手动点击校准分选"
        )

    def _on_calibrate_clicked(self) -> None:
        if not self._current_requires_calibration():
            return
        try:
            self._worker.request_calibration(duration_s=self._calib_duration_s, min_blocks=12)
        except Exception as exc:
            self._report_error("无法启动校准", str(exc))
            return
        self._sync_controls_state()

    def _on_clear_data_clicked(self) -> None:
        for dlg in list(self._detail_dialogs.values()):
            dlg.close()
        self._detail_dialogs.clear()
        self.worker.reset_data()
        self.worker.set_global_threshold(self._manual_threshold_uv)
        self._set_threshold_display(self._manual_threshold_uv)
        self._last_calibrating = False
        self.spike_panel.reset_data()
        rates = self._state.get_firing_rates()
        self.heatmap_panel.update_heatmap(rates, self.worker.active_channels, {})
        self._refresh_auto_threshold_label()
        self.heatmap_panel.set_filter_hint(
            "已清除当前数据；阈值重置为初始值，模型/自动阈值将重新建立"
        )
        self._show_toast(
            f"已清除当前数据，阈值重置为 {self._manual_threshold_uv:.0f} µV"
        )
        self._sync_controls_state()

    def _on_recv_buffer_changed(self, value: float) -> None:
        self._recv_buffer_bytes = int(round(float(value) * 1024 * 1024))
        self._settings["recv_buffer_mb"] = float(value)
        saved = save_settings(self._settings)
        if not saved:
            self._show_toast("缓冲区保存失败，请检查用户目录写权限", success=False)
            return
        if not self._worker.is_connected:
            self._show_toast(f"缓冲区已保存：{float(value):.2f} MB（下次连接生效）")
            return
        applied = self._worker.set_recv_buffer_bytes(self._recv_buffer_bytes)
        actual = self._worker.get_recv_buffer_bytes()
        if applied:
            extra = "（重连后完全生效）" if actual else ""
            self._show_toast(f"缓冲区修改成功：{float(value):.2f} MB{extra}")
        else:
            self._show_toast(
                "缓冲区已保存，但当前连接无法调整，请断开重连后生效",
                success=False,
            )

    def _show_toast(self, text: str, success: bool = True, duration_ms: int = 1800) -> None:
        """在主窗口顶部居中显示无按钮、自动消失的提示。"""
        bg = "#1f6f4a" if success else "#8a4b1f"
        self._toast.setStyleSheet(
            f"background-color: {bg}; color: #ffffff; border-radius: 6px;"
            " padding: 6px 14px; font-weight: 600;"
        )
        self._toast.setText(text)
        self._toast.adjustSize()
        width = min(max(self._toast.width() + 28, 260), max(220, self.width() - 40))
        height = max(32, self._toast.height() + 8)
        self._toast.resize(width, height)
        self._toast.move((self.width() - width) // 2, 8)
        self._toast.show()
        self._toast.raise_()
        self._toast_timer.start(int(duration_ms))

    def _on_threshold_changed(self, value: float) -> None:
        if self.auto_threshold_check.isChecked():
            return
        self._manual_threshold_uv = float(value)
        self._worker.set_global_threshold(value)
        self.auto_threshold_label.setText(f"手动阈值：{value:.0f} µV")
        self._show_toast(f"阈值修改成功：{value:.0f} µV")

    def _set_threshold_display(self, value: float) -> None:
        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(float(value))
        self.threshold_spin.blockSignals(False)

    def _on_auto_threshold_toggled(self, checked: bool) -> None:
        self._worker.set_auto_threshold(bool(checked))
        self.threshold_spin.setEnabled(not checked)
        if checked:
            self.auto_threshold_label.setText("自动阈值：校准后按 3.5σ 计算")
            self._refresh_auto_threshold_label()
        else:
            self._set_threshold_display(self._manual_threshold_uv)
            self.auto_threshold_label.setText(
                f"手动阈值：{self._manual_threshold_uv:.0f} µV"
            )

    def _refresh_auto_threshold_label(self) -> None:
        if not self.auto_threshold_check.isChecked():
            self._set_threshold_display(self._manual_threshold_uv)
            self.auto_threshold_label.setText(
                f"手动阈值：{self._manual_threshold_uv:.0f} µV"
            )
            return
        values = self._worker.auto_threshold_values
        if not values:
            self.auto_threshold_label.setText("自动阈值：校准后按 3.5σ 计算")
            return
        vals = sorted(values.values())
        lo, hi = vals[0], vals[-1]
        n = len(vals)
        median = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
        self._set_threshold_display(median)
        self.auto_threshold_label.setText(f"自动阈值：{lo:.0f} ~ {hi:.0f} µV（3.5σ）")

    def _on_show_unsorted_toggled(self, checked: bool) -> None:
        self.channel_grid.set_show_unsorted_in_sort(checked)
        self.snaps_panel.set_show_unsorted(checked)

    def _on_artifact_rejection_toggled(self, checked: bool) -> None:
        self._worker.set_artifact_rejection(checked)
        hint = (
            "已开启跨通道同步伪迹屏蔽（±0.3 ms / ≥50% 通道）"
            if checked
            else "已关闭跨通道同步伪迹屏蔽"
        )
        self.heatmap_panel.set_filter_hint(hint)

    def _on_bottom_tab_changed(self, _index: int) -> None:
        current = self.bottom_tabs.currentWidget()
        if current is self.snaps_panel:
            self.snaps_panel.refresh_from_state(self._state, self._state.get_firing_rates())
        elif current is self.raster_panel:
            self._last_raster_t = time.perf_counter()
            self.raster_panel.refresh_from_state(self._state, self._state.get_active_channels())

    def _on_y_scale_changed(self) -> None:
        y_scale = self.yscale_combo.currentData()
        if y_scale is None:
            y_scale = "auto"
        self.channel_grid.set_y_scale(y_scale)
        self.snaps_panel.set_y_scale(y_scale)

    def _select_focused_channel(self, channel_index: int) -> None:
        ch = int(channel_index)
        self._state.set_focused_channel(ch)
        self.channel_grid.set_selected_channel(ch)
        self.snaps_panel.set_channel(ch)

    def _on_grid_size_changed(self) -> None:
        new_size = int(self.grid_size_combo.currentData() or 16)
        self._grid_size = new_size
        self.heatmap_panel.set_grid_size(new_size)

        current = self._worker.active_channels
        total = self._state.get_status_snapshot().total_channels
        if len(current) < new_size:
            seen = set(current)
            expanded = list(current)
            for ch in range(total):
                if ch not in seen:
                    expanded.append(ch)
                    seen.add(ch)
                if len(expanded) >= new_size:
                    break
            self._apply_active_channels(expanded)
        elif len(current) > new_size:
            self._apply_active_channels(current[:new_size])

    def _apply_active_channels(self, channel_indices: Sequence[int]) -> None:
        selected = [int(ch) for ch in channel_indices][: self._grid_size]
        if not selected:
            return
        try:
            self._worker.set_active_channels(selected)
        except Exception as exc:
            self._report_error("切换通道失败", str(exc))
            return
        self.spike_panel.set_channels(selected)
        self._sync_controls_state()

    def _on_top_n_requested(self, top_n: int) -> None:
        target_size = 32 if top_n >= 32 else 16
        if self._grid_size != target_size:
            idx = self.grid_size_combo.findData(target_size)
            if idx >= 0:
                self.grid_size_combo.blockSignals(True)
                self.grid_size_combo.setCurrentIndex(idx)
                self.grid_size_combo.blockSignals(False)
            self._grid_size = target_size
            self.heatmap_panel.set_grid_size(target_size)

        rates = self._state.get_firing_rates()
        top_channels = select_top_active_channels(rates, top_n=target_size)
        if not top_channels:
            self.heatmap_panel.set_filter_hint("当前暂无可用通道数据", is_error=True)
            return
        self._apply_active_channels(top_channels)
        self.heatmap_panel.set_filter_hint(
            f"已锁定全阵列最活跃 Top {len(top_channels)} 通道："
            f"{top_channels[:6]}{'...' if len(top_channels) > 6 else ''}"
        )

    def _on_sorted_only_requested(self) -> None:
        templates_map = self._state.get_templates_map()
        observed_map = self._state.get_observed_units_map()
        sorted_channels = select_sorted_channels(
            templates_map, observed_map, max_count=self._grid_size
        )
        if not sorted_channels:
            self.heatmap_panel.set_filter_hint(
                "暂未发现已分选出单元的通道（请先校准分选或选择支持聚类的算法）",
                is_error=True,
            )
            return
        self._apply_active_channels(sorted_channels)
        self.heatmap_panel.set_filter_hint(
            f"仅看已分选单元通道（共 {len(sorted_channels)} 个）："
            f"{sorted_channels[:8]}{'...' if len(sorted_channels) > 8 else ''}"
        )

    def _on_reset_channels_requested(self) -> None:
        total = self._state.get_status_snapshot().total_channels
        default_channels = list(range(min(self._grid_size, total)))
        self._apply_active_channels(default_channels)
        self.heatmap_panel.search_input.clear()
        self.heatmap_panel.set_filter_hint(
            f"已重置为默认连续通道（0–{default_channels[-1]}）"
        )

    def _open_channel_detail(self, channel_index: int) -> None:
        existing = self._detail_dialogs.get(channel_index)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            existing.refresh()
            return
        dialog = ChannelDetailDialog(channel_index=channel_index, state=self._state, parent=self)
        dialog.finished.connect(lambda _res, ch=channel_index: self._detail_dialogs.pop(ch, None))
        self._detail_dialogs[channel_index] = dialog
        dialog.show()

    def _refresh_open_dialogs(self) -> None:
        for ch_idx in list(self._detail_dialogs):
            dlg = self._detail_dialogs.get(ch_idx)
            if dlg is not None and dlg.isVisible():
                dlg.refresh()

    def _sync_controls_state(self) -> None:
        if self._op_inflight:
            self.acquire_btn.setEnabled(False)
            self.acquire_btn.setText(self._op_label)
            return
        connected = self._worker.is_connected
        running = self._worker.is_running
        status = self._state.get_status_snapshot()

        active = running or self._listen_mode
        self.source_combo.setEnabled(not active)
        self.acquire_btn.setEnabled(True)
        self.acquire_btn.setText("断开" if active else "连接")
        self.calibrate_btn.setEnabled(
            connected
            and running
            and not status.calibrating
            and self._current_requires_calibration()
        )
        self.sorter_combo.setEnabled(not status.calibrating)
        self.mode_combo.setEnabled(not status.calibrating)
        self.max_clusters_spin.setEnabled(not status.calibrating)
        self.auto_threshold_check.setEnabled(not status.calibrating)

    def _on_timer_timeout(self) -> None:
        t0 = time.perf_counter()
        self._on_ui_tick()
        if self._ui_timer_active:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            delay_ms = max(4, int(round(self._ui_target_interval_ms - elapsed_ms)))
            self._ui_timer.start(delay_ms)

    def _on_ui_tick(self) -> None:
        now = time.perf_counter()
        if self._last_tick_t is not None:
            dt = now - self._last_tick_t
            if dt > 1e-4:
                inst_fps = 1.0 / dt
                self._fps_ema = (
                    inst_fps if self._fps_ema <= 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)
                )
        self._last_tick_t = now

        rates = self._state.get_firing_rates()
        active = self._state.get_active_channels()
        active_tuple = tuple(active)
        unit_counts = self._state.get_channel_unit_counts()

        if now - self._last_heatmap_t >= 0.10:
            self.heatmap_panel.update_heatmap(rates, active, unit_counts)
            self._last_heatmap_t = now
        self.spike_panel.refresh_from_state(self._state, rates)
        self._refresh_open_dialogs()

        status = self._state.get_status_snapshot()
        if self._last_calibrating and not status.calibrating:
            # 校准（自动或手动）刚结束：把提示从“收集中”更新为最终结果
            self.heatmap_panel.set_filter_hint(status.calib_message)
            self._refresh_auto_threshold_label()
        self._last_calibrating = status.calibrating
        self.fps_label.setText(f"UI 刷新: {self._fps_ema:.1f} FPS")
        self.latency_label.setText(f"分选延迟: {status.avg_batch_latency_ms:.2f} ms/块")
        self.dropped_label.setText(f"丢帧数: {status.dropped_count}")
        self.active_ch_label.setText(
            f"激活通道: {status.active_channel_count} / {status.total_channels}"
        )

        requires_calibration = self._current_requires_calibration()
        self.calib_progress.setVisible(requires_calibration and status.calibrating)
        if status.calibrating:
            self.calib_progress.setValue(status.calib_progress)
            self.calib_progress.setFormat(f"{status.calib_progress}%")
        if (
            not self._op_inflight
            and self.auto_threshold_check.isChecked()
            and self._worker.auto_threshold_values
        ):
            if "~" not in self.auto_threshold_label.text():
                self._refresh_auto_threshold_label()
        if not requires_calibration:
            self.calib_status_label.setText("校准状态: 在线学习（无需校准）")
        else:
            self.calib_status_label.setText(f"校准状态: {status.calib_message}")
        if status.calibrating:
            style_key = "calibrating"
            calib_color = ACCENT_WARNING
        elif status.is_calibrated:
            style_key = "calibrated"
            calib_color = ACCENT_SUCCESS
        elif status.last_error:
            style_key = "error"
            calib_color = ACCENT_DANGER
        else:
            style_key = "idle"
            calib_color = TEXT_MUTED

        if style_key != self._last_calib_style_key:
            self._last_calib_style_key = style_key
            self.calib_status_label.setStyleSheet(f"color: {calib_color};")

        dropped_warn = status.dropped_count > 0
        if dropped_warn != self._last_dropped_warn:
            self._last_dropped_warn = dropped_warn
            drop_color = ACCENT_WARNING if dropped_warn else ACCENT_PRIMARY
            self.dropped_label.setStyleSheet(f"color: {drop_color};")

        if self._rx_watchdog_enabled:
            self._check_rx_watchdog(status)
        self._sync_controls_state()

    def _check_rx_watchdog(self, status) -> None:
        if not self._rx_watchdog_enabled or self._op_inflight:
            return
        """检测 5001/5002 哪一路停止排空；只在收到过数据后告警，避免 RHX Stop 误报。"""
        if not self._worker.is_running or self._listen_mode:
            self._rx_alerted = False
            return
        stats = self._worker.rx_stats()
        if not stats:
            return
        wf_bytes = int(stats.get("waveform_bytes", 0))
        sp_bytes = int(stats.get("spike_bytes", 0))
        if wf_bytes <= 0 and sp_bytes <= 0:
            self._rx_alerted = False
            return

        problems: list[str] = []
        if wf_bytes > 0:
            age = float(stats.get("waveform_age_s", -1.0))
            if not stats.get("waveform_reader_alive", False):
                problems.append("5001 波形 reader 已停止")
            elif age > 2.0:
                problems.append(f"5001 波形 {age:.1f}s 无数据")
        if sp_bytes > 0:
            age = float(stats.get("spike_age_s", -1.0))
            if not stats.get("spike_reader_alive", False):
                problems.append("5002 Spike reader 已停止")
            elif age > 2.0:
                problems.append(f"5002 Spike {age:.1f}s 无数据")

        if problems:
            loop_w = float(stats.get("waveform_loop_age_s", -1.0))
            loop_s = float(stats.get("spike_loop_age_s", -1.0))
            if max(loop_w, loop_s) > 2.0:
                problems.append("reader 线程长时间未被调度（GIL 饥饿）")
        if not problems:
            if self._rx_alerted:
                self._rx_alerted = False
                self.heatmap_panel.set_filter_hint("RX watchdog：数据流已恢复")
                self._show_toast("RHX 数据流已恢复")
            return
        if self._rx_alerted:
            return
        self._rx_alerted = True
        message = "RX watchdog：" + "；".join(problems)
        self.heatmap_panel.set_filter_hint(message, is_error=True)
        self._show_toast(message, success=False, duration_ms=5000)
        self._write_rx_log(message, stats)

    @staticmethod
    def _write_rx_log(message: str, stats: dict) -> None:
        path = settings_path().parent / "rx_watchdog.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "message": message,
                "stats": stats,
            }
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        self._ui_timer_active = False
        self._ui_timer.stop()
        self._op_generation += 1
        self._op_inflight = False
        self._stop_rx_monitor()
        for dlg in list(self._detail_dialogs.values()):
            dlg.close()
        self._detail_dialogs.clear()
        self._worker.disconnect()
        super().closeEvent(event)


def launch_gui(
    default_source: str = "rhx",
    default_sorter: str = "online_gmm",
    default_grid_size: int = 16,
    auto_connect: bool = False,
    auto_start: bool = False,
    max_clusters: int = 4,
) -> int:
    """配置 pyqtgraph 与 PySide6 应用并启动主监控窗口。"""
    # 更细的 GIL 切换粒度，降低接收线程被长任务饿死的概率。
    sys.setswitchinterval(0.001)
    pg.setConfigOptions(antialias=False, useOpenGL=False)
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)

    def _source_factory(source_key: str) -> BaseDataSource:
        if source_key == "rhd":
            if not rhd_path:
                raise ValueError("未指定 .rhd 回放文件路径（请通过 --rhd 传入）")
            return RHDReplaySource(rhd_path=rhd_path, realtime=True, loop=True)
        return _default_source_factory(source_key)

    window = MainWindow(
        default_source=default_source,
        default_sorter=default_sorter,
        default_grid_size=default_grid_size,
        auto_connect=auto_connect,
        auto_start=auto_start,
        max_clusters=max_clusters,
    )
    # 防止在外部已创建 QApplication 的场景下局部引用被提前垃圾回收
    app._intan_main_window = window  # type: ignore[attr-defined]
    window.show()
    if owns_app:
        return int(app.exec())
    return 0
