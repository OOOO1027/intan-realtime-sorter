"""PySide6 + pyqtgraph 四页联动实时分选主窗口。"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..io import BaseDataSource, RHDReplaySource, RHXClient, SyntheticDemoSource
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
from .overview_panel import OverviewPanel
from .plots import number
from .population_panel import PopulationPanel, prepare_population
from .settings_dialog import SettingsDialog
from .snaps_panel import TDTSnapsWorkbench
from .state import (
    UIStateStore,
    select_sorted_channels,
    select_top_active_channels,
)
from .theme import (
    ACCENT_DANGER,
    ACCENT_WARNING,
    build_dark_stylesheet,
)
from .worker import AcquisitionWorker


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
        *,
        demo_channels: int = 64,
        demo_scenario: str = "standard_2unit",
        replay: str = "",
        rhx_host: str = "127.0.0.1",
    ) -> None:
        super().__init__(parent)
        self._source_factory = source_factory or self._make_source
        self.replay_path = replay
        self._demo_channels = demo_channels
        self._demo_scenario = demo_scenario
        self._host = rhx_host
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="display")
        self._jobs = {}
        self._due = {}
        self._statistics = {}
        self._display_token = None
        self._alert = ""
        self._frozen = False
        self._versions = {}
        self._export = None
        self._fps_frames = 0
        self._fps_start = time.perf_counter()
        self._calib_duration_s = float(calib_duration_s)
        self._grid_size = default_grid_size if default_grid_size in (32, 64) else 16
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
        self._fps_ema: float = 0.0
        self._manual_threshold_uv = -50.0
        self._listen_mode = False
        self._op_inflight = False
        self._op_generation = 0
        self._op_label = ""
        self._rx_alerted = False
        self._rx_watchdog_enabled = os.environ.get("INTAN_RX_WATCHDOG", "1") == "1"
        self._rx_monitor_stop = threading.Event()
        self._rx_monitor_thread: threading.Thread | None = None
        self._settings = load_settings()
        try:
            recv_mb = float(self._settings.get("recv_buffer_mb", 4.0))
        except (TypeError, ValueError):
            recv_mb = 4.0
        recv_mb = min(16.0, max(0.25, recv_mb))
        self._recv_buffer_bytes = int(round(recv_mb * 1024 * 1024))

        self.setWindowTitle("Intan 实时分选 · 等待连接")
        self.setMinimumSize(1220, 740)
        self.resize(1360, 840)
        self.setStyleSheet(build_dark_stylesheet())

        self._setup_ui(default_source)
        self.heatmap_panel._title_label.setText("等待通道表")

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

        # 固定 25 FPS（40 ms）UI 刷新定时器
        self._ui_timer = QTimer(self)
        self._ui_timer.setTimerType(Qt.PreciseTimer)
        self._ui_timer.setInterval(40)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start()

        self._update_calibration_controls()

        if auto_connect:
            self.connect_source()
            if auto_start and self._worker.is_connected:
                self.start_acquisition()

    @property
    def state(self) -> UIStateStore:
        """Return the shared presentation state."""
        return self._state

    @property
    def worker(self) -> AcquisitionWorker:
        """Return the acquisition controller."""
        return self._worker

    def _setup_ui(self, default_source: str) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(9, 7, 9, 3)
        root.setSpacing(6)
        row1 = QHBoxLayout()
        root.addLayout(row1)
        self.settings_dialog = SettingsDialog(self._host, self._recv_buffer_bytes / 2**20, self)
        self.recv_buf_spin = self.recv_buffer_spin = self.settings_dialog.recv
        self.recv_buf_spin.valueChanged.connect(self._on_recv_buffer_changed)
        self.source_combo = QComboBox()
        for key, label in (
            ("rhx", "Intan RHX (只读安全)"),
            ("control", "Intan RHX (可写控制)"),
            ("replay", "本地 .rhd 文件回放"),
            ("demo", "内置科研仿真"),
        ):
            self.source_combo.addItem(label, key)
        self.source_combo.setCurrentIndex(max(0, self.source_combo.findData(default_source)))
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.file_btn = QPushButton("选择文件")
        self.dir_btn = QPushButton("目录")
        self.file_btn.clicked.connect(lambda: self._choose(False))
        self.dir_btn.clicked.connect(lambda: self._choose(True))
        self.speed_combo = QComboBox()
        for speed in (0.5, 1, 2, 5):
            self.speed_combo.addItem(f"{speed}×", speed)
        self.speed_combo.setCurrentIndex(1)
        self.speed_combo.currentIndexChanged.connect(self._speed)
        self.pause_btn = QPushButton("暂停")
        self.pause_btn.clicked.connect(self._pause)
        self.demo_channels_combo = QComboBox()
        self.demo_channels_combo.addItems(["32", "64", "128", "1024"])
        self.demo_channels_combo.setCurrentText(str(self._demo_channels))
        self.demo_scenario_combo = QComboBox()
        for label, name in (
            ("标准双单元", "standard_2unit"),
            ("50Hz奇次谐波", "harmonic_50hz"),
            ("同步伪迹+坏道", "stim_artifact_and_bad_ch"),
            ("纯噪声", "pure_noise"),
        ):
            self.demo_scenario_combo.addItem(label, name)
        self.demo_scenario_combo.setCurrentIndex(
            self.demo_scenario_combo.findData(self._demo_scenario)
        )
        self.warning = QLabel("▲ 将写输出与阈值，断开时尝试恢复")
        self.warning.setStyleSheet(f"color:{ACCENT_WARNING}")
        self.acquire_btn = self.connect_btn = QPushButton("连接")
        self.connect_btn.setObjectName("PrimaryButton")
        self.connect_btn.clicked.connect(self._on_acquire_clicked)
        self.freeze_btn = QPushButton("冻结画面")
        self.freeze_btn.setCheckable(True)
        self.freeze_btn.toggled.connect(self._freeze)
        self.clear_screen_btn = QPushButton("清屏")
        self.clear_screen_btn.clicked.connect(self._clear_screen)
        self.clear_btn = QPushButton("重置分选")
        self.clear_btn.setObjectName("DangerButton")
        self.clear_btn.setToolTip("保留连接，新开算法段并重新学习")
        self.clear_btn.clicked.connect(self._on_clear_data_clicked)
        self.export_btn = QPushButton("导出统计")
        self.export_btn.clicked.connect(self._export_data)
        self.settings_btn = QPushButton("高级设置…")
        self.settings_btn.clicked.connect(self.settings_dialog.show)
        self.freeze_label = QLabel()
        self.freeze_label.setStyleSheet(f"color:{ACCENT_WARNING}")
        for widget in (
            self.source_combo,
            self.warning,
            self.file_btn,
            self.dir_btn,
            self.speed_combo,
            self.pause_btn,
            self.demo_channels_combo,
            self.demo_scenario_combo,
            self.connect_btn,
            self.freeze_btn,
            self.freeze_label,
        ):
            row1.addWidget(widget)
        row1.addStretch()
        for widget in (self.clear_screen_btn, self.clear_btn, self.export_btn, self.settings_btn):
            row1.addWidget(widget)
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        root.addLayout(row2)
        self.sorter_combo = QComboBox()
        for item in ALGORITHM_CATALOG:
            self.sorter_combo.addItem(item["label"], item["key"])
        sorter_idx = self.sorter_combo.findData(self._algorithm_key)
        if sorter_idx >= 0:
            self.sorter_combo.setCurrentIndex(sorter_idx)
        self.sorter_combo.currentIndexChanged.connect(self._on_sorter_changed)
        row2.addWidget(self.sorter_combo)

        self.mode_combo = QComboBox()
        for key, label in MODE_CATALOG:
            self.mode_combo.addItem(label, key)
        mode_idx = self.mode_combo.findData(self._mode)
        if mode_idx >= 0:
            self.mode_combo.setCurrentIndex(mode_idx)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        row2.addWidget(self.mode_combo)

        self.max_clusters_label = QLabel("上限")
        row2.addWidget(self.max_clusters_label)
        self.max_clusters_spin = QSpinBox()
        self.max_clusters_spin.setRange(1, 8)
        self.max_clusters_spin.setValue(self._max_clusters)
        self.max_clusters_spin.setToolTip(
            "每通道（多通道模式为每组）最多聚出的单元数；K-means 用它作为 K 的上限"
        )
        self.max_clusters_spin.valueChanged.connect(self._on_max_clusters_changed)
        row2.addWidget(self.max_clusters_spin)

        self.calibrate_btn = QPushButton("校准分选")
        self.calibrate_btn.setObjectName("CalibrateButton")
        self.calibrate_btn.clicked.connect(self._on_calibrate_clicked)
        row2.addWidget(self.calibrate_btn)

        self.calib_progress = QProgressBar()
        self.calib_progress.setRange(0, 100)
        self.calib_progress.setValue(0)
        self.calib_progress.setFixedWidth(65)
        self.calib_progress.setMaximumWidth(220)
        self.calib_progress.setFormat("%p%")
        self.calib_progress.setVisible(False)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(-5000.0, -1.0)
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

        self.auto_threshold_label = QLabel("手动阈值：-50 µV")
        self.auto_threshold_label.setObjectName("MutedLabel")

        self.threshold_spin.setEnabled(not self.auto_threshold_check.isChecked())

        self.artifact_reject_check = QCheckBox("抑制同步伪迹")
        self.artifact_reject_check.setChecked(False)
        self.artifact_reject_check.setToolTip(
            "屏蔽 ±0.3 ms 内跨越 ≥50% 观测通道（至少 8 通道）的同步刺激/共模伪迹"
        )
        self.artifact_reject_check.toggled.connect(self._on_artifact_rejection_toggled)

        self.algo_combo = self.sorter_combo
        self.auto_threshold_check.setParent(self)
        self.auto_threshold_check.hide()
        self.auto_threshold_label.setParent(self)
        self.auto_threshold_label.hide()
        self.auto_threshold_mode_combo = QComboBox()
        self.auto_threshold_mode_combo.addItems(["手动", "单次估计", "滚动追踪"])
        self.auto_threshold_mode_combo.currentIndexChanged.connect(self._auto_mode)
        row2.addWidget(self.auto_threshold_mode_combo)
        self.harmonic_notch_check = QCheckBox("50Hz谐波陷波")
        self.car_check = QCheckBox("CAR参考")
        self.mask_bad_check = QCheckBox("屏蔽坏道")
        self.artifact_check = self.artifact_reject_check
        for w in (
            self.harmonic_notch_check,
            self.car_check,
            self.artifact_check,
            self.mask_bad_check,
        ):
            row2.addWidget(w)
            if w != self.artifact_check:
                w.toggled.connect(self._preprocess)
        row2.addStretch()
        row2.addWidget(QLabel("观察"))
        self.grid_size_combo = QComboBox()
        self.grid_size_combo.addItem("16 通道", 16)
        self.grid_size_combo.addItem("32 通道", 32)
        self.grid_size_combo.addItem("64 通道", 64)
        grid_idx = self.grid_size_combo.findData(self._grid_size)
        if grid_idx >= 0:
            self.grid_size_combo.setCurrentIndex(grid_idx)
        self.grid_size_combo.currentIndexChanged.connect(self._on_grid_size_changed)
        row2.addWidget(self.grid_size_combo)
        self.grid_combo = self.grid_size_combo
        cards = QHBoxLayout()
        self.kpi_cards = []
        for title in ("通道覆盖", "事件计数", "分选单元", "发放与占窗", "信号健康", "链路与画面"):
            label = QLabel(title + "　—")
            label.setObjectName("KPI")
            label.setFixedHeight(68)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            cards.addWidget(label, 1)
            self.kpi_cards.append(label)
        root.addLayout(cards)
        self.heatmap_panel = HeatmapOverviewPanel()
        self.heatmap_panel.setMinimumWidth(200)

        self.heatmap_panel.set_channels_metadata(self._state.channels)
        self.heatmap_panel.set_grid_size(self._grid_size)
        self.heatmap_panel.channelsSelected.connect(self._apply_active_channels)
        self.heatmap_panel.topNRequested.connect(self._on_top_n_requested)
        self.heatmap_panel.sortedOnlyRequested.connect(self._on_sorted_only_requested)
        self.heatmap_panel.resetChannelsRequested.connect(self._on_reset_channels_requested)

        self.spike_panel = ChannelSpikePanel()
        self.spike_panel.set_channels_metadata(self._state.channels)
        self.spike_panel.set_channels(self._state.get_active_channels())
        self.spike_panel.channelDoubleClicked.connect(self._open_channel_detail)

        self.snaps_panel = TDTSnapsWorkbench()
        active = self._state.get_active_channels()
        self.snaps_panel.set_channel(active[0] if active else 0)
        self.snaps_panel.set_threshold_uv(self.threshold_spin.value())
        self.overview_panel = OverviewPanel(self.heatmap_panel)
        self.population_panel = PopulationPanel()
        self.right_tabs = self.view_tabs = QTabWidget()
        for w, title in (
            (self.overview_panel, "全局总览"),
            (self.spike_panel, "逐通道行视图"),
            (self.snaps_panel, "单通道工作台 (Snaps)"),
            (self.population_panel, "群体发放与阵列频谱"),
        ):
            self.view_tabs.addTab(w, title)
        root.addWidget(self.view_tabs, 1)
        self.overview_panel.activated.connect(self._focus)
        self.overview_panel.unitActivated.connect(self._focus_unit)
        self.spike_panel.focusRequested.connect(self._focus)
        self.snaps_panel.thresholdChanged.connect(self._channel_threshold)
        self.view_tabs.currentChanged.connect(self._on_right_tab_changed)
        status = QStatusBar()
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)
        self.source_label = QLabel()
        self.wave_label = QLabel("5001 波形: 未启动")
        self.event_label = QLabel("5002 事件: 未启动")
        self.dropped_label = QLabel("丢帧数: 0")
        self.latency_label = QLabel("批耗时: —")
        self.fps_label = QLabel("UI 刷新: — FPS")
        self.epoch_label = QLabel("Epoch 0")
        self.calib_status_label = QLabel("未连接")
        self.calib_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for w in (
            self.source_label,
            self.wave_label,
            self.event_label,
            self.dropped_label,
            self.latency_label,
            self.fps_label,
            self.epoch_label,
            self.calib_progress,
        ):
            if w not in (self.source_label, self.calib_progress):
                status.addWidget(QLabel("|"))
            status.addWidget(w)
        status.addWidget(QLabel("|"))
        status.addWidget(self.calib_status_label, 1)
        dismiss = QPushButton("清提示")
        dismiss.clicked.connect(lambda: self._state.set_error(""))
        status.addWidget(dismiss)
        self._source_changed()
        self._prepare_source()

    def _source_changed(self) -> None:
        key = self.source_combo.currentData()
        self.warning.setVisible(key == "control")
        for w in (self.file_btn, self.dir_btn, self.speed_combo, self.pause_btn):
            w.setVisible(key == "replay")
        for w in (self.demo_channels_combo, self.demo_scenario_combo):
            w.setVisible(key == "demo")
        self.source_label.setText(
            "来源: "
            + {"rhx": "RHX 只读", "control": "RHX 控制", "demo": "模拟", "replay": "回放"}[key]
        )
        if hasattr(self, "_current_source_label") and not self.worker.is_connected:
            self.source_label.setText(self._current_source_label + " · 已断开")
            return
        self.heatmap_panel.source_events = key != "replay"
        self.population_panel.mode_combo.setCurrentIndex(int(key == "replay"))
        self.population_panel.mode_combo.setEnabled(key != "replay")

    def _choose(self, directory: bool) -> None:
        path = (
            QFileDialog.getExistingDirectory(self, "选择回放目录")
            if directory
            else (QFileDialog.getOpenFileName(self, "选择记录", "", "RHD (*.rhd)")[0])
        )
        if path:
            self.replay_path = path
            self.file_btn.setToolTip(path)
            self._show_toast(Path(path).name)

    def _speed(self) -> None:
        if self.worker.is_connected:
            self.worker.control_replay(speed=self.speed_combo.currentData())

    def _pause(self) -> None:
        paused = not self.worker.rx_stats().get("paused", False)
        self.worker.control_replay(paused=paused)
        self.pause_btn.setText("继续" if paused else "暂停")

    def _prepare_source(self) -> None:
        self._rhx_config = self.settings_dialog.config(self.source_combo.currentData() != "control")
        self._demo_channels = int(self.demo_channels_combo.currentText())
        self._demo_scenario = self.demo_scenario_combo.currentData()
        self._speed_value = self.speed_combo.currentData()

    def _make_source(self, key: str) -> BaseDataSource:
        if threading.current_thread() is threading.main_thread():
            self._prepare_source()
        if key in ("rhx", "control"):
            from dataclasses import replace

            return RHXClient(replace(self._rhx_config, read_only=key == "rhx"))
        if key == "demo":
            return SyntheticDemoSource(self._demo_channels, self._demo_scenario)
        if key == "replay" and self.replay_path:
            return RHDReplaySource(self.replay_path, speed=self._speed_value)
        raise ValueError("请先选择 .rhd 文件或目录")

    def _freeze(self, on: bool) -> None:
        self._frozen = on
        self.freeze_label.setText(time.strftime("%H:%M:%S · 仅暂停画面") if on else "")
        self.freeze_btn.setText("恢复实时" if on else "冻结画面")
        self._due.clear()
        self._versions.clear()

    def _clear_screen(self) -> None:
        self._state.clear_display()
        self.spike_panel.reset_data()
        self.snaps_panel.reset_data()
        self._show_toast("已清除显示波形，保留模型与统计")

    def _export_data(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "导出会话至新目录")
        if directory:
            from datetime import datetime

            path = Path(directory) / datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
            self.export_btn.setEnabled(False)
            self._export = self._pool.submit(self.worker.export_snapshot, path)

    def _auto_mode(self, index: int) -> None:
        self.auto_threshold_check.blockSignals(True)
        self.auto_threshold_check.setChecked(bool(index))
        self.auto_threshold_check.blockSignals(False)
        self.worker.set_auto_threshold_mode(("manual", "once", "rolling")[index])
        self.threshold_spin.setEnabled(not index)
        self._refresh_auto_threshold_label()

    def _channel_threshold(self, ch: int, value: float) -> None:
        if self.auto_threshold_check.isChecked():
            self._show_toast("自动阈值生效中，切到手动后可逐道调整", False)
            self.snaps_panel.set_threshold_uv(self.state.get_channel_threshold(ch))
            return
        try:
            self.worker.set_channel_threshold(ch, value)
        except Exception as exc:
            self._report_error("单道阈值同步失败", str(exc), False)

    def _preprocess(self) -> None:
        self.worker.set_preprocessing_options(
            harmonic_notch=self.harmonic_notch_check.isChecked(),
            car=self.car_check.isChecked(),
            mask_bad_channels=self.mask_bad_check.isChecked(),
        )

    def _focus_unit(self, ch: int, uid: int) -> None:
        self._focus(ch)
        if self.snaps_panel.focused_channel == ch:
            self.snaps_panel.select_unit(uid)

    def _focus(self, ch: int) -> None:
        if self.snaps_panel.pin_check.isChecked() and self.snaps_panel.focused_channel != ch:
            self._show_toast("已固定本道，取消固定后可跳转")
            return
        self.snaps_panel.set_channel(ch)
        self.view_tabs.setCurrentIndex(2)

    def _report_error(self, title: str, message: str, show_popup: bool = True) -> None:
        self._state.set_error(message)
        self.heatmap_panel.set_filter_hint(message, is_error=True)
        self.calib_status_label.setText(f"状态提示: {message}")
        self.calib_status_label.setStyleSheet(f"color: {ACCENT_DANGER};")
        if show_popup and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QMessageBox.warning(self, title, message)

    def connect_source(self, silent: bool = False) -> bool:
        """连接当前选中的数据源。"""
        self._prepare_source()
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

        self._connected(meta)
        return True

    def _connected(self, meta: object) -> None:
        for dlg in list(self._detail_dialogs.values()):
            dlg.close()
        self._source_changed()
        self._current_source_label = self.source_label.text()
        self.overview_panel.search.clear()
        self.overview_panel.filter_combo.setCurrentIndex(0)
        self.overview_panel.table.clearSelection()
        self.snaps_panel.pin_check.setChecked(False)
        self.snaps_panel.set_channel(0)
        self.setWindowTitle(f"Intan {meta.num_channels} 通道实时 Spike 分选监控系统")
        self.heatmap_panel.set_channels_metadata(meta.channels)
        self.spike_panel.set_channels_metadata(meta.channels)
        self._apply_active_channels(self._worker.active_channels[: self._grid_size])
        self.heatmap_panel.set_filter_hint(
            f"已连接 {meta.source_name}（{meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz）"
        )
        self._start_rx_monitor()
        self._alert = ""
        self._rx_alerted = False
        self.freeze_btn.setChecked(False)
        self.pause_btn.setText("暂停")
        self._show_toast(f"已连接 {meta.source_name}（{meta.num_channels} 通道）")
        self._sync_controls_state()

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
            expected = len(self._worker.active_channels) * float(self._state.sample_rate_hz) * 2.0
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
        """Disconnect and retire automatic estimates."""
        self._stop_rx_monitor()
        self._listen_mode = False
        self._listen_timer.stop()
        self._worker.disconnect()
        self._worker.clear_auto_thresholds()
        self._refresh_auto_threshold_label()
        self.heatmap_panel.set_filter_hint("已断开数据源连接")
        self._show_toast("已断开数据源连接")
        self._sync_controls_state()

    def start_acquisition(self, silent: bool = False) -> bool:
        """Start sampling and tear down a failed startup."""
        try:
            self._worker.start_acquisition()
        except Exception as exc:
            self._worker.disconnect()
            self._stop_rx_monitor()
            self._show_toast(f"启动失败 · {exc}", False)
            self._report_error("启动采集失败", str(exc), show_popup=not silent)
            self._sync_controls_state()
            return False
        self._apply_active_channels(self.worker.active_channels[: self._grid_size])
        self._sync_controls_state()
        return True

    def stop_acquisition(self) -> None:
        """Stop sampling without losing the connection."""
        self._worker.stop_acquisition()
        self._sync_controls_state()

    def _on_acquire_clicked(self) -> None:
        """两态按钮：未连接 -> 后台连接并采集；采集中 -> 后台断开。"""
        if self._op_inflight:
            return
        if self._worker.is_connected and not self.worker.is_running and not self._listen_mode:
            if not self.state.get_status_snapshot().last_error:
                self.start_acquisition()
                return
        if self._worker.is_connected or self._listen_mode:
            self._listen_mode = False
            self._listen_timer.stop()
            self._start_disconnect_task()
            return
        self._listen_mode = self.source_combo.currentData() in ("rhx", "control")
        self._sync_controls_state()
        self._start_connect_task()

    def _begin_op(self, label: str) -> int:
        self._op_generation += 1
        for widget in (
            self.source_combo,
            self.demo_channels_combo,
            self.demo_scenario_combo,
            self.file_btn,
            self.dir_btn,
            self.speed_combo,
            self.settings_btn,
        ):
            widget.setEnabled(False)
        self._op_inflight = True
        self._op_label = label
        self.acquire_btn.setEnabled(False)
        self.acquire_btn.setText(label)
        return self._op_generation

    def _start_connect_task(self) -> None:
        if self._op_inflight:
            return
        self._prepare_source()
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
            if gen != getattr(self, "_op_generation", gen):
                self._worker.disconnect()
                return
            self._worker.start_acquisition()
            if gen != getattr(self, "_op_generation", gen):
                self._worker.disconnect()
                return
        except Exception as exc:
            meta = None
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
            self._report_error("启动失败", message, False)
            self._show_toast("启动失败 · " + message, False)
            if self._listen_mode:
                self._listen_timer.start(1000)
            self._sync_controls_state()
            return
        self._listen_mode = False
        self._listen_timer.stop()
        self._connected(meta)

    def _on_disconnect_finished(self, gen: int, ok: bool, message: str) -> None:
        if gen != self._op_generation:
            return
        self._op_inflight = False
        self.acquire_btn.setEnabled(True)
        self._listen_mode = False
        self._listen_timer.stop()
        self._worker.clear_auto_thresholds()
        self._refresh_auto_threshold_label()
        self.heatmap_panel.set_filter_hint("已断开数据源连接" if ok else message)
        if not ok:
            self.state.set_error(message)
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
        self.artifact_check.setEnabled(self.worker.supports_artifact_rejection)
        if not self.artifact_check.isEnabled():
            self.artifact_check.setChecked(False)

    def _update_calibration_controls(self) -> None:
        requires = self._current_requires_calibration()
        self.calibrate_btn.setVisible(requires)
        self._update_algorithm_controls()
        self.calib_progress.setVisible(requires and self._state.get_status_snapshot().calibrating)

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
        auto_threshold = self.auto_threshold_check.isChecked()
        self.worker.reset_data()
        if auto_threshold:
            # 自动阈值：回到初始阈值，让后台按清除后的新数据重新估计；
            # 手动阈值下则保留用户当前设置，不清除时也不改动。
            self.worker.set_global_threshold(self._manual_threshold_uv)
            self._set_threshold_display(self._manual_threshold_uv)
        self.spike_panel.reset_data()
        self.snaps_panel.reset_data()
        rates = self._state.get_firing_rates()
        self.heatmap_panel.update_heatmap(rates, self.worker.active_channels, {})
        self._refresh_auto_threshold_label()
        if auto_threshold:
            hint = "已清除当前数据；自动阈值已重置为初始值，将按新数据重新估计"
            toast = (
                "已清除当前数据，自动阈值重置为初始值并重新估计"
                f"（初始 {self._manual_threshold_uv:.0f} µV）"
            )
        else:
            hint = f"已清除当前数据；保留当前手动阈值 {self._manual_threshold_uv:.0f} µV"
            toast = f"已清除当前数据，保留阈值 {self._manual_threshold_uv:.0f} µV"
        self.heatmap_panel.set_filter_hint(hint)
        self._show_toast(toast)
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
        bg = "#21557B" if success else "#794516"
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
        try:
            self._worker.set_global_threshold(value)
        except Exception as exc:
            self._report_error("阈值同步失败", str(exc), False)
            return
        self.auto_threshold_label.setText(f"手动阈值：{value:.0f} µV")
        self._show_toast(f"阈值修改成功：{value:.0f} µV")
        ch = self.snaps_panel.focused_channel
        self.snaps_panel.set_threshold_uv(self.state.get_channel_threshold(ch, value))

    def _set_threshold_display(self, value: float) -> None:
        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(float(value))
        self.threshold_spin.blockSignals(False)

    def _on_auto_threshold_toggled(self, checked: bool) -> None:
        self.auto_threshold_mode_combo.setCurrentIndex(int(checked))
        self.threshold_spin.setEnabled(not checked)
        if checked:
            self.auto_threshold_label.setText("自动阈值：校准后按 3.5σ 计算")
            self._refresh_auto_threshold_label()
        else:
            self._set_threshold_display(self._manual_threshold_uv)
            self.auto_threshold_label.setText(f"手动阈值：{self._manual_threshold_uv:.0f} µV")

    def _refresh_auto_threshold_label(self) -> None:
        if not self.auto_threshold_check.isChecked():
            self._set_threshold_display(self._manual_threshold_uv)
            self.auto_threshold_label.setText(f"手动阈值：{self._manual_threshold_uv:.0f} µV")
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

    def _on_right_tab_changed(self, _index: int) -> None:
        self._due.pop("heat", None)
        if not self._frozen and self.right_tabs.currentWidget() is self.snaps_panel:
            self.snaps_panel.refresh_from_state(self._state, self._state.get_firing_rates())

    def _on_artifact_rejection_toggled(self, checked: bool) -> None:
        self._worker.set_artifact_rejection(bool(checked))
        self.heatmap_panel.set_filter_hint(
            "已开启同步伪迹抑制（±0.3 ms / ≥50% 通道）" if checked else "已关闭同步伪迹抑制"
        )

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
        """应用激活通道集合；TDT 面板是独立查看器，不跟随这里的任何选择。"""
        selected = [int(ch) for ch in channel_indices][: self._grid_size]
        if not selected:
            self.spike_panel.set_channels(self.worker.active_channels)
            return
        try:
            self._worker.set_active_channels(selected)
        except Exception as exc:
            self._report_error("切换通道失败", str(exc))
            return
        self.spike_panel.set_channels(self.worker.active_channels)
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
            ("回放按已观测通道本地均率排序 · " if not self.heatmap_panel.source_events else "")
            + f"已锁定最活跃 Top {len(top_channels)} 通道："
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
        self.heatmap_panel.set_filter_hint(f"已重置为默认连续通道（0–{default_channels[-1]}）")

    def _open_channel_detail(self, channel_index: int) -> None:
        existing = self._detail_dialogs.get(channel_index)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            existing.refresh()
            return
        dialog = ChannelDetailDialog(channel_index=channel_index, state=self._state, parent=self)
        dialog.finished.connect(lambda _res, ch=channel_index: self._detail_dialogs.pop(ch, None))
        dialog.statistics = self._statistics
        dialog.refresh()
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

        active = connected or self._listen_mode
        self.settings_btn.setEnabled(True)
        self.speed_combo.setEnabled(True)
        for w in (
            self.source_combo,
            self.demo_channels_combo,
            self.demo_scenario_combo,
            self.file_btn,
            self.dir_btn,
            self.settings_dialog.host,
            *self.settings_dialog.ports,
        ):
            w.setEnabled(not active)
        self.pause_btn.setEnabled(running)
        self.acquire_btn.setEnabled(True)
        ready = connected and not running and not status.last_error
        self.acquire_btn.setText("启动采集" if ready else "断开" if active else "连接")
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
        self.auto_threshold_mode_combo.setEnabled(not status.calibrating)

    def _ready(self, name: str, now: float, interval: float) -> bool:
        if now < self._due.get(name, 0):
            return False
        self._due[name] = now + interval
        return True

    def _task(
        self, name: str, token: tuple, now: float, interval: float, fn: Callable, *args
    ) -> object:
        job = self._jobs.get(name)
        result = None
        if job:
            key, future = job
            if not future.done():
                return None
            self._jobs.pop(name)
            if key == token:
                try:
                    result = future.result()
                except Exception as exc:
                    self._versions.pop(name, None)
                    self.state.set_error(f"{name} 计算失败 · {exc}")
        version = (token, self.state.display_clock()[:2], tuple(self.state.get_active_channels()))
        if version != self._versions.get(name) and self._ready(name, now, interval):
            self._versions[name] = version
            self._jobs[name] = token, self._pool.submit(fn, *args)
        return result

    def _cards(self, data: dict, status) -> None:
        d = data["summary"]
        channels = data["channels"]

        def median(key: str, factor: int = 1) -> str:
            """Summarize channels with exposure and a measurement."""
            vals = [
                getattr(c, key)
                for c in channels
                if c.effective_samples and getattr(c, key) is not None
            ]
            return number(np.median(vals) if vals else None, factor)

        bad = sum(c.health not in ("normal", "untested") for c in channels)
        avg = number(d["mean_channel_rate_hz"])
        events = d["rhx_events"] if self.heatmap_panel.source_events else "—"
        values = [
            (
                "通道覆盖",
                f"识别 {d['recognized']} · 有效 {d['with_data']}",
                f"可用 {d['usable']} · 在算 {d['sorting']}",
            ),
            ("事件计数", f"RHX {events}", f"本地 {d['local_candidates']} · U0 {d['unassigned']}"),
            (
                "分选单元",
                f"软件组 {d['software_groups']} · 合格 SUA {d['sua']}",
                f"MUA {d['mua']} · 噪声 {d['noise']}",
            ),
            ("发放与占窗", f"单道均率 {avg} Hz", f"2ms占窗 {number(d['occupancy_2ms'], 100)}%"),
            (
                "信号健康",
                f"底噪 σ {median('noise_sigma_uv')} µV",
                f"谐波 {median('harmonic_fraction', 100)}% · 坏道 {bad}",
            ),
            (
                "链路与画面",
                f"延迟 {status.avg_batch_latency_ms:.1f} ms",
                f"缺口 {len(data['gaps'])} · {self._fps_ema:.1f} FPS",
            ),
        ]
        import re

        for label, (title, value, subtitle) in zip(self.kpi_cards, values):
            size = 18 if len(value) < 15 else 14
            label.setText(
                f'<span style="color:#ACBDCF;font-size:12px">{title}</span><br>'
                f'<b style="font-size:{size}px">{value}</b><br>{subtitle}'
            )
            label.setToolTip(re.sub("<[^>]+>", " ", label.text()))

    def _status(self, now: float, status) -> None:
        if now - self._fps_start >= 1:
            self._fps_ema = self._fps_frames / (now - self._fps_start)
            self._fps_frames = 0
            self._fps_start = now
        if not self._op_inflight:
            self._check_rx_watchdog(status)
            stats = self.worker.rx_stats()
            self._sync_controls_state()
            if self.auto_threshold_check.isChecked():
                self._refresh_auto_threshold_label()
                self.threshold_spin.setToolTip(self.auto_threshold_label.text())
            if self.settings_dialog.isVisible():
                actual = self.worker.get_recv_buffer_bytes()
                self.settings_dialog.actual.setText(f"{actual / 2**20:.2f} MiB" if actual else "—")
            for i, (kind, label, text) in enumerate(
                (("waveform", self.wave_label, "波形"), ("spike", self.event_label, "事件")), 1
            ):
                port = self.settings_dialog.ports[i].value()
                key = self.source_combo.currentData()
                state = "未启动"
                if key == "replay" and kind == "spike":
                    state = "不适用"
                elif status.running and key in ("demo", "replay"):
                    state = "暂停" if stats.get("paused") else "活跃"
                    if not stats.get("running", True):
                        state = "已结束"
                elif status.running:
                    state = "等待"
                    if stats.get(kind + "_bytes"):
                        state = "活跃" if stats.get(kind + "_age_s", 0) < 2 else "超时"
                    if not stats.get(kind + "_reader_alive", True) or not stats.get(
                        kind + "_decoder_alive", True
                    ):
                        state = "已停止"
                label.setText(f"{port} {text}: {state}")
        fps = "UI" if status.running else "UI 刷新"
        dropped = "丢帧" if status.running else "丢帧数"
        self.fps_label.setText(f"{fps}: {self._fps_ema:.1f} FPS")
        self.latency_label.setText(f"批耗时: {status.avg_batch_latency_ms:.1f} ms")
        self.dropped_label.setText(
            f"缺口: {len(self.state.get_gap_intervals())} | {dropped}: {status.dropped_count}"
        )
        self.epoch_label.setText(f"Epoch {self.state.epoch_id}")
        self.calib_progress.setVisible(status.calibrating)
        self.calib_progress.setValue(status.calib_progress)
        error = self._alert or status.last_error
        msg = error or (
            status.calib_message
            if status.running and self._current_requires_calibration()
            else f"抑制伪迹: {status.suppressed_artifact_count}"
            if status.running
            else "等待启动"
            if status.connected
            else "未连接"
        )
        self.calib_status_label.setText(msg)
        self.calib_status_label.setToolTip(msg)
        self.calib_status_label.setStyleSheet(f"color:{ACCENT_WARNING}" if error else "")

    def _on_ui_tick(self) -> None:
        now = time.perf_counter()
        self._fps_frames += 1
        state = self.state
        if self._export and self._export.done():
            try:
                path = self._export.result()
                files = " · ".join(sorted(p.name for p in path.iterdir()))
                self._show_toast(f"已导出 {path}\n{files}", duration_ms=6000)
                self.export_btn.setToolTip(str(path) + "\n" + files)
            except Exception as exc:
                state.set_error(f"导出失败 · {exc}")
            self._export = None
            self.export_btn.setEnabled(True)
        if self._ready("status", now, 0.24):
            self._status(now, state.get_status_snapshot())
        if self._frozen or self._op_inflight:
            return
        tab = self.view_tabs.currentIndex()
        token = (state.session_id, state.epoch_id)
        if token != self._display_token:
            self._display_token = token
            self._statistics = {}
            self.heatmap_panel.summaries = []
            for dlg in self._detail_dialogs.values():
                dlg.statistics = {}
            self.spike_panel.quality = {}
            self.snaps_panel.statistics = {}
            self._due.clear()
            self._versions.clear()
        data = (
            self._task("统计", token, now, 0.5, state.get_statistics_snapshot, 0.5)
            if token[0]
            else None
        )
        if data is not None:
            self._statistics = data
            self._cards(data, state.get_status_snapshot())
            self.snaps_panel.statistics = data
            self.spike_panel.quality = {
                (u.channel_index, u.unit_id): u.metrics.grade for u in data["units"]
            }
            for dlg in self._detail_dialogs.values():
                dlg.statistics = data
        if self._statistics and getattr(self, "_shown", None) != (tab, id(self._statistics)):
            if tab == 0:
                self.overview_panel.display(self._statistics)
            if tab == 3:
                self.population_panel.display_statistics(self._statistics)
            self._shown = tab, id(self._statistics)
        if tab == 0 and self._ready("heat", now, 0.16):
            rates = state.get_firing_rates()
            active = state.get_active_channels()
            heat = self.heatmap_panel
            if (
                heat.summaries is not getattr(self, "_painted", None)
                or active != heat._active_channels
                or not np.array_equal(rates, heat._last_rates)
            ):
                self._painted = heat.summaries
                heat.update_heatmap(rates, active)
        # 旧调用方写入 0 表示主动请求一次行快照，隐藏时不进行周期刷新。
        if tab == 1 or self.spike_panel._last_refresh == 0:
            self.spike_panel.refresh_from_state(state, state.get_firing_rates())
        if tab == 2:
            self.snaps_panel.refresh_from_state(state, state.get_firing_rates())
        if tab == 3:
            pop = self.population_panel
            local = bool(pop.mode_combo.currentIndex())
            sec = pop.window_combo.currentData()
            result = self._task(
                "群体",
                (*token, local, sec, pop.u0.isChecked()),
                now,
                0.16,
                prepare_population,
                state,
                local,
                sec,
                max(1, int(pop.raster.getViewBox().width())),
                pop.u0.isChecked(),
            )
            if result is not None:
                pop.display(result)
        if tab in (2, 3):
            ch = self.snaps_panel.focused_channel if tab == 2 else None
            spectra = self._task("频谱", (*token, ch), now, 1.0, state.get_spectra, ch)
            if spectra is not None:
                if tab == 2:
                    health = state.get_channel_health().get(ch)
                    self.snaps_panel.voltage.display(spectra, health.sigma_uv if health else None)
                    self.snaps_panel.rhythm.display(spectra)
                else:
                    self.population_panel.voltage.display(spectra)
        if self._detail_dialogs and self._ready("detail", now, 0.5):
            self._refresh_open_dialogs()

    def _check_rx_watchdog(self, status) -> None:
        if not self._rx_watchdog_enabled or self._op_inflight:
            return
        if not self._worker.is_running or self._listen_mode:
            self._rx_alerted = False
            self._alert = ""
            return
        stats = self._worker.rx_stats()
        if not stats:
            return
        wf_bytes = int(stats.get("waveform_bytes", 0))
        sp_bytes = int(stats.get("spike_bytes", 0))

        problems: list[str] = []
        for prefix, port in (("waveform", 5001), ("spike", 5002)):
            if stats.get(prefix + "_decoder_alive") is False:
                problems.append(f"{port} 解码线程停止")
            if stats.get(prefix + "_reader_alive") is False and not stats.get(prefix + "_bytes"):
                problems.append(f"{port} 读取线程停止")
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
                self._alert = ""
                self.heatmap_panel.set_filter_hint("RX watchdog：数据流已恢复")
                self._show_toast("RHX 数据流已恢复")
            return
        self._alert = " ◆ " + " / ".join(problems)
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
        """Stop display work and detach the source on close."""
        self._ui_timer.stop()
        self._listen_timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=False)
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
    *,
    demo_channels: int = 64,
    demo_scenario: str = "standard_2unit",
    replay: str = "",
    rhx_host: str = "127.0.0.1",
) -> int:
    """配置 pyqtgraph 与 PySide6 应用并启动主监控窗口。"""
    # 更细的 GIL 切换粒度，降低接收线程被长任务饿死的概率。
    sys.setswitchinterval(0.001)
    pg.setConfigOptions(antialias=False, useOpenGL=False)
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
    window = MainWindow(
        default_source=default_source,
        default_sorter=default_sorter,
        default_grid_size=default_grid_size,
        auto_connect=auto_connect,
        auto_start=auto_start,
        max_clusters=max_clusters,
        demo_channels=demo_channels,
        demo_scenario=demo_scenario,
        replay=replay,
        rhx_host=rhx_host,
    )
    # 防止在外部已创建 QApplication 的场景下局部引用被提前垃圾回收
    app._intan_main_window = window  # type: ignore[attr-defined]
    window.show()
    if owns_app:
        return int(app.exec())
    return 0
