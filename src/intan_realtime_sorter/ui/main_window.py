"""PySide6 + pyqtgraph 两级联动多通道实时分选监控主窗口。"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..io import BaseDataSource, MockDataSource, RHDReplaySource, RHXClient, read_rhd_header
from ..sorting import list_sorters
from .channel_detail_dialog import ChannelDetailDialog
from .channel_grid import ChannelComparisonGrid
from .heatmap_panel import HeatmapOverviewPanel
from .raster_panel import JointRasterPanel
from .session_report import session_report
from .snaps_panel import TDTSnapsWorkbench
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
    TEXT_MUTED,
    build_dark_stylesheet,
)
from .worker import AcquisitionWorker


def _default_source_factory(source_key: str) -> BaseDataSource:
    if source_key == "mock":
        return MockDataSource(
            num_channels=1024,
            sample_rate_hz=30000.0,
            block_size=128,
            spike_prob_per_block=0.14,
            realtime=True,
        )
    if source_key == "rhx":
        return RHXClient()
    raise ValueError(f"未知数据源类型：{source_key}")


class MainWindow(QMainWindow):
    """Intan 1024 通道两级联动实时分选监控主窗口。"""

    def __init__(
        self,
        default_source: str = "mock",
        default_sorter: str = "pca_gmm_online",
        default_grid_size: int = 16,
        auto_connect: bool = False,
        auto_start: bool = False,
        source_factory: Callable[[str], BaseDataSource] | None = None,
        calib_duration_s: float = 2.5,
        parent: QWidget | None = None,
        *,
        rhd_path: str | None = None,
        initial_channel_count: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._source_factory = source_factory or _default_source_factory
        self._rhd_path = rhd_path
        self._connected_key: str | None = None
        self._calib_duration_s = float(calib_duration_s)
        self._grid_size = default_grid_size if default_grid_size in (16, 32, 64) else 16
        self._state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
        count = self._grid_size if initial_channel_count is None else initial_channel_count
        if not 1 <= count <= self._grid_size:
            raise ValueError("初始观察通道数超出所选网格范围")
        self._state.set_active_channels(list(range(count)))

        available_sorters = list_sorters()
        registered_names = {item["name"] for item in available_sorters}
        initial_sorter = (
            default_sorter
            if default_sorter in registered_names
            else (available_sorters[0]["name"] if available_sorters else "pca_gmm_online")
        )
        self._worker = AcquisitionWorker(
            state=self._state,
            sorter_name=initial_sorter,
            global_threshold_uv=-50.0,
        )

        self._detail_dialogs: dict[int, ChannelDetailDialog] = {}
        self._last_tick_t: float | None = None
        self._fps_ema: float = 0.0
        self._last_heatmap_t: float = 0.0
        self._last_heatmap_active: tuple[int, ...] = ()
        self._last_hidden_tab_t: float = 0.0
        self._last_raster_t: float = 0.0
        self._last_total_units: int = 0
        self._last_calib_style_key: str = ""
        self._last_dropped_warn: bool | None = None
        self._last_displayed_error = ""
        self._ui_timer_active: bool = True
        self._ui_target_interval_ms: float = 30.0

        self.setWindowTitle(f"Intan 实时分选 · {__version__}")
        self.resize(1360, 840)
        self.setStyleSheet(build_dark_stylesheet())

        self._setup_ui(available_sorters, default_source, initial_sorter)
        self._source_changed()

        # 非堆叠单次重装精准定时器（目标 ~33 FPS），避免 Windows 事件循环回调堆积
        self._ui_timer = QTimer(self)
        self._ui_timer.setSingleShot(True)
        self._ui_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._ui_timer.timeout.connect(self._on_timer_timeout)
        self._ui_timer.start(int(self._ui_target_interval_ms))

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

    def _setup_ui(
        self,
        available_sorters: Sequence[dict],
        default_source: str,
        initial_sorter: str,
    ) -> None:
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
        self.source_combo.addItem("离线模拟", "mock")
        self.source_combo.addItem("Intan RHX", "rhx")
        self.source_combo.addItem("本地 RHD 回放", "rhd")
        src_idx = self.source_combo.findData(default_source)
        if src_idx >= 0:
            self.source_combo.setCurrentIndex(src_idx)
        row1.addWidget(self.source_combo)
        self.open_replay_btn = QPushButton("打开回放…")
        self.open_replay_btn.setToolTip("选择本地 .rhd 文件。请先停止当前采集并断开 RHX。")
        self.open_replay_btn.clicked.connect(self.open_replay_file)
        row1.addWidget(self.open_replay_btn)

        self.connect_btn = QPushButton("连接")
        self.connect_btn.setObjectName("PrimaryButton")
        self.connect_btn.clicked.connect(self._on_connect_clicked)
        row1.addWidget(self.connect_btn)

        self.acquire_btn = QPushButton("开始采集")
        self.acquire_btn.clicked.connect(self._on_acquire_clicked)
        row1.addWidget(self.acquire_btn)

        row1.addWidget(self._make_vsep())

        row1.addWidget(QLabel("分选算法："))
        self.sorter_combo = QComboBox()
        for info in available_sorters:
            mode_tag = "多通道" if info["supports_multichannel"] else "单通道"
            label = f"{info['display_name']} [{mode_tag}]"
            self.sorter_combo.addItem(label, info["name"])
        sorter_idx = self.sorter_combo.findData(initial_sorter)
        if sorter_idx >= 0:
            self.sorter_combo.setCurrentIndex(sorter_idx)
        self.sorter_combo.currentIndexChanged.connect(self._on_sorter_changed)
        row1.addWidget(self.sorter_combo)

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
        self.calib_progress.setFormat("未校准")
        row1.addWidget(self.calib_progress)
        row1.addStretch(1)
        self.export_btn = QPushButton("导出联调记录")
        self.export_btn.setToolTip("保存当前设置与性能摘要，不导出文件名、波形或原始日志")
        self.export_btn.clicked.connect(self.export_session_report)
        row1.addWidget(self.export_btn)
        ctrl_vbox.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel("阈值："))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(-500.0, -5.0)
        self.threshold_spin.setSingleStep(5.0)
        self.threshold_spin.setDecimals(0 if default_source == "rhx" else 1)
        self.threshold_spin.setValue(-50.0)
        self.threshold_spin.setSuffix(" µV")
        self.threshold_spin.setKeyboardTracking(False)
        self.threshold_spin.setToolTip("RHX 模式会写入激活通道的硬件检波阈值（整数微伏）")
        self.threshold_spin.valueChanged.connect(self._on_threshold_changed)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        row2.addWidget(self.threshold_spin)

        row2.addWidget(QLabel("显示模式："))
        self.display_mode_combo = QComboBox()
        self.display_mode_combo.addItem("分栏对比：原始 vs Sort", "split")
        self.display_mode_combo.addItem("TDT 单格彩色Sort", "tdt")
        self.display_mode_combo.addItem("同框叠加", "overlay")
        self.display_mode_combo.currentIndexChanged.connect(self._on_display_mode_changed)
        row2.addWidget(self.display_mode_combo)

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
        self.grid_size_combo.addItem("64 通道", 64)
        self.grid_size_combo.setToolTip("按数据源实际通道数限制，超过 32 路自动使用紧凑网格")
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
        legend_label = QLabel("图例：灰白=原始  彩色=分选单元  粗线=模板  双击=聚类与ISI")
        legend_label.setObjectName("MutedLabel")
        legend_label.setToolTip(legend_label.text())
        legend_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row2.addWidget(legend_label, stretch=1)
        ctrl_vbox.addLayout(row2)
        root_layout.addWidget(control_bar)

        # 2. 主体两级联动分割区
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.heatmap_panel = HeatmapOverviewPanel()
        self.heatmap_panel.setMinimumWidth(300)
        self.heatmap_panel.setMaximumWidth(420)
        self.heatmap_panel.set_channels_metadata(self._state.channels)
        self.heatmap_panel.set_grid_size(self._grid_size)
        self.heatmap_panel.channelsSelected.connect(self._apply_active_channels)
        self.heatmap_panel.channelClicked.connect(self._select_focused_channel)
        self.heatmap_panel.topNRequested.connect(self._on_top_n_requested)
        self.heatmap_panel.sortedOnlyRequested.connect(self._on_sorted_only_requested)
        self.heatmap_panel.resetChannelsRequested.connect(self._on_reset_channels_requested)
        main_splitter.addWidget(self.heatmap_panel)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.channel_grid = ChannelComparisonGrid()
        self.channel_grid.set_channels_metadata(self._state.channels)
        self.channel_grid.set_channels(self._state.get_active_channels())
        self.channel_grid.set_selected_channel(self._state.focused_channel)
        self.channel_grid.set_threshold_uv(self.threshold_spin.value())
        self.channel_grid.channelSelected.connect(self._select_focused_channel)
        self.channel_grid.channelDoubleClicked.connect(self._open_channel_detail)
        right_splitter.addWidget(self.channel_grid)

        self.bottom_tabs = QTabWidget()
        self.snaps_panel = TDTSnapsWorkbench()
        self.snaps_panel.set_channel(self._state.focused_channel)
        self.snaps_panel.set_threshold_uv(self.threshold_spin.value())
        self.raster_panel = JointRasterPanel()
        self.bottom_tabs.addTab(self.snaps_panel, "TDT 分选工作台 (Snaps)")
        self.bottom_tabs.addTab(self.raster_panel, "多通道联合时间轴 Raster")
        self.bottom_tabs.currentChanged.connect(self._on_bottom_tab_changed)
        right_splitter.addWidget(self.bottom_tabs)
        right_splitter.setStretchFactor(0, 3)
        right_splitter.setStretchFactor(1, 2)
        right_splitter.setSizes([430, 320])

        main_splitter.addWidget(right_splitter)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 3)
        main_splitter.setSizes([330, 1010])
        root_layout.addWidget(main_splitter, stretch=1)

        # 3. 底部状态栏
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.fps_label = QLabel("UI 刷新: 0.0 FPS")
        self.latency_label = QLabel("分选计算: 0.00 ms/块")
        self.dropped_label = QLabel("丢帧数: — · 事件丢弃 —")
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
        sep.setStyleSheet("color: #2A3444;")
        return sep

    def _report_error(self, title: str, message: str) -> None:
        self._state.set_error(message)
        self.heatmap_panel.set_filter_hint(message, is_error=True)
        self.calib_status_label.setText(f"状态提示: {message}")
        self.calib_status_label.setStyleSheet(f"color: {ACCENT_DANGER};")
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QMessageBox.warning(self, title, message)

    def _source_changed(self) -> None:
        key = self.source_combo.currentData()
        self.threshold_spin.setDecimals(0 if key == "rhx" else 1)
        if key == "rhx":
            self.heatmap_panel.set_filter_hint(
                "连接会将当前阈值写入选中的 RHX 通道。请先核对阈值与通道。",
                is_warning=True,
            )
        elif key == "rhd":
            self.heatmap_panel.set_filter_hint(
                "点击「打开回放…」选择 .rhd 文件，加载后点击「开始回放」。"
            )
        else:
            self.heatmap_panel.set_filter_hint("模拟数据仅用于演示。连接后点击「开始采集」。")
        self._sync_controls_state()

    def open_replay_file(self) -> bool:
        """先核对文件头，取消或无效文件均不替换当前数据源。"""
        if self._worker.is_running or (self._worker.is_connected and self._connected_key == "rhx"):
            return False
        path, _ = QFileDialog.getOpenFileName(
            self, "打开 Intan 记录", self._rhd_path or "", "Intan RHD (*.rhd *.RHD)"
        )
        if not path:
            return False
        try:
            header = read_rhd_header(path)
            if not header.channels or header.num_data_blocks < 1:
                raise ValueError("没有可回放的放大器数据")
        except Exception as exc:
            self._report_error("回放文件无效", f"无法读取 RHD 文件，请核对格式与完整性。{exc}")
            return False

        if self._worker.is_connected:
            self.disconnect_source()
        self._rhd_path = path
        self.source_combo.setCurrentIndex(self.source_combo.findData("rhd"))
        return self.connect_source()

    def export_session_report(self) -> bool:
        """保存点按时刻的摘要，刻意不包含文件路径、设备名和原始错误文本。"""
        if self._connected_key is None:
            return False
        report = session_report(
            self._state.get_status_snapshot(),
            source=self._connected_key,
            sample_rate_hz=self._state.sample_rate_hz,
            threshold_uv=self.worker.global_threshold_uv,
            artifact_filter=self.artifact_reject_check.isChecked(),
            fps=self._fps_ema,
            grid_size=self._grid_size,
            calibration_seconds=self._calib_duration_s,
            backend=self.worker.calibration_backend,
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "保存联调记录", "intan-session.md", "Markdown (*.md)"
        )
        if not path:
            return False
        target = Path(path)
        if target.suffix.lower() != ".md":
            target = Path(path + ".md")
        try:
            with target.open("x", encoding="utf-8") as stream:
                stream.write(report)
        except FileExistsError:
            self.heatmap_panel.set_filter_hint("同名文件已存在，请改名保存。", is_error=True)
            return False
        except OSError as exc:
            self.heatmap_panel.set_filter_hint(f"保存失败，{exc}", is_error=True)
            return False
        self.heatmap_panel.set_filter_hint("联调记录已保存。分享前请复核实验信息。")
        return True

    def connect_source(self) -> bool:
        """连接当前选中的数据源。"""
        source_key = str(self.source_combo.currentData() or "mock")
        try:
            if source_key == "rhd":
                if not self._rhd_path:
                    return self.open_replay_file()
                source = RHDReplaySource(self._rhd_path, realtime=True, loop=True)
            else:
                source = self._source_factory(source_key)
            meta = self._worker.connect(source)
        except NotImplementedError as exc:
            self._report_error("数据源暂未实现", str(exc))
            self._sync_controls_state()
            return False
        except Exception as exc:
            self._report_error("连接数据源失败", f"无法连接 {source_key}：{exc}")
            self._sync_controls_state()
            return False

        self._connected_key = source_key
        self.source_combo.setToolTip("")
        self.setWindowTitle(
            f"Intan 实时分选 · {__version__} · {self.source_combo.currentText()} · "
            f"{meta.num_channels} 通道 / {meta.sample_rate_hz:g} Hz"
        )
        for dialog in list(self._detail_dialogs.values()):
            dialog.close()
        self._last_heatmap_active = ()
        self._last_hidden_tab_t = 0
        self.heatmap_panel.set_channels_metadata(self._state.channels)
        self.channel_grid.set_channels_metadata(self._state.channels)
        self._apply_active_channels(self._worker.active_channels[: self._grid_size])
        hint = (
            f"已连接 {self.source_combo.currentText()} · "
            f"{meta.num_channels} 路 @ {meta.sample_rate_hz:g} Hz"
        )
        if source_key == "rhd":
            hint += " · 点击「开始回放」，文件将循环播放"
            self.source_combo.setToolTip(Path(self._rhd_path).name)
        elif source_key == "mock":
            hint += " · 点击「开始采集」查看合成信号"
        else:
            hint += " · 换组会短暂中断波形并写入所选通道阈值"
        self.heatmap_panel.set_filter_hint(hint)
        self._sync_controls_state()
        return True

    def disconnect_source(self) -> None:
        self._worker.disconnect()
        self._connected_key = None
        self.setWindowTitle(f"Intan 实时分选 · {__version__}")
        self.source_combo.setToolTip("")
        for dialog in list(self._detail_dialogs.values()):
            dialog.close()
        self.heatmap_panel.set_filter_hint("已断开数据源连接")
        self._sync_controls_state()

    def start_acquisition(self) -> bool:
        try:
            self._worker.start_acquisition()
        except Exception as exc:
            self._report_error("启动采集失败", str(exc))
            self._sync_controls_state()
            return False
        hint = {
            "mock": "正在使用合成信号，可点击「校准分选」查看模板。",
            "rhd": "正在循环回放，停止后再次开始将从头播放。",
            "rhx": "正在接收 RHX 数据，切换通道组会短暂中断波形。",
        }
        self.heatmap_panel.set_filter_hint(hint[self._connected_key])
        self._sync_controls_state()
        return True

    def stop_acquisition(self) -> None:
        self._worker.stop_acquisition()
        self.heatmap_panel.set_filter_hint("已停止，可导出联调记录或断开连接。")
        self._sync_controls_state()

    def _on_connect_clicked(self) -> None:
        if self._worker.is_connected:
            self.disconnect_source()
        else:
            self.connect_source()

    def _on_acquire_clicked(self) -> None:
        if self._worker.is_running:
            self.stop_acquisition()
        else:
            self.start_acquisition()

    def _on_sorter_changed(self) -> None:
        sorter_name = str(self.sorter_combo.currentData() or "pca_gmm_online")
        try:
            new_sorter = self._worker.switch_sorter(sorter_name)
        except Exception as exc:
            self._report_error("切换分选算法失败", str(exc))
            return
        self.heatmap_panel.set_filter_hint(
            f"已切换算法：{new_sorter.display_name or new_sorter.name}"
        )
        self._refresh_open_dialogs()

    def _on_calibrate_clicked(self) -> None:
        try:
            self._worker.request_calibration(duration_s=self._calib_duration_s, min_blocks=12)
        except Exception as exc:
            self._report_error("无法启动校准", str(exc))
            return
        self._sync_controls_state()

    def _on_calib_duration_changed(self) -> None:
        dur = self.calib_duration_combo.currentData()
        if dur is not None:
            self._calib_duration_s = float(dur)

    def _on_threshold_changed(self, value: float) -> None:
        try:
            self._worker.set_global_threshold(value)
        except Exception as exc:
            self.threshold_spin.blockSignals(True)
            self.threshold_spin.setValue(self._worker.global_threshold_uv)
            self.threshold_spin.blockSignals(False)
            self._report_error("阈值更新失败", str(exc))
            self._sync_controls_state()
            return
        self.channel_grid.set_threshold_uv(value)
        self.snaps_panel.set_threshold_uv(value)

    def _on_display_mode_changed(self) -> None:
        mode = str(self.display_mode_combo.currentData() or "split")
        self.channel_grid.set_display_mode(mode)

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
        if ch not in self._worker.active_channels:
            return
        self._state.set_focused_channel(ch)
        self.channel_grid.set_selected_channel(ch)
        self.snaps_panel.set_channel(ch)

    def _on_grid_size_changed(self) -> None:
        new_size = int(self.grid_size_combo.currentData() or 16)
        previous = self._grid_size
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
            current = expanded
        if not self._apply_active_channels(current[:new_size]):
            self._set_grid_size(previous)

    def _apply_active_channels(self, channel_indices: Sequence[int]) -> bool:
        selected = [int(ch) for ch in channel_indices][: self._grid_size]
        if not selected:
            return False
        try:
            self._worker.set_active_channels(selected)
        except Exception as exc:
            self._report_error("切换通道失败", str(exc))
            self._sync_controls_state()
            return False
        self.channel_grid.set_channels(selected)
        self._select_focused_channel(self._state.focused_channel)
        self._sync_controls_state()
        return True

    def _set_grid_size(self, size: int) -> None:
        self.grid_size_combo.blockSignals(True)
        self.grid_size_combo.setCurrentIndex(self.grid_size_combo.findData(size))
        self.grid_size_combo.blockSignals(False)
        self._grid_size = size
        self.heatmap_panel.set_grid_size(size)

    def _on_top_n_requested(self, top_n: int) -> None:
        target_size = 64 if top_n >= 64 else (32 if top_n >= 32 else 16)
        previous = self._grid_size
        rates = self._state.get_firing_rates()
        top_channels = select_top_active_channels(rates, top_n=target_size)
        if not top_channels:
            self.heatmap_panel.set_filter_hint("当前暂无可用通道数据", is_error=True)
            return
        self._set_grid_size(target_size)
        if not self._apply_active_channels(top_channels):
            self._set_grid_size(previous)
            return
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
        if not self._apply_active_channels(sorted_channels):
            return
        self.heatmap_panel.set_filter_hint(
            f"仅看已分选单元通道（共 {len(sorted_channels)} 个）："
            f"{sorted_channels[:8]}{'...' if len(sorted_channels) > 8 else ''}"
        )

    def _on_reset_channels_requested(self) -> None:
        total = self._state.get_status_snapshot().total_channels
        default_channels = list(range(min(self._grid_size, total)))
        if not self._apply_active_channels(default_channels):
            return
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
        self._detail_dialogs[channel_index] = dialog
        dialog.show()

    def _refresh_open_dialogs(self) -> None:
        for ch_idx in list(self._detail_dialogs):
            dlg = self._detail_dialogs.get(ch_idx)
            if dlg is not None and dlg.isVisible():
                dlg.refresh()

    def _sync_controls_state(self) -> None:
        connected = self._worker.is_connected
        running = self._worker.is_running
        status = self._state.get_status_snapshot()

        self.source_combo.setEnabled(not connected)
        self.open_replay_btn.setEnabled(
            not running and not (connected and self._connected_key == "rhx")
        )
        self.export_btn.setEnabled(self._connected_key is not None)
        self.connect_btn.setText("断开" if connected else "连接")
        self.acquire_btn.setEnabled(connected)
        if self.source_combo.currentData() == "rhd":
            self.acquire_btn.setText("停止回放" if running else "开始回放")
        else:
            self.acquire_btn.setText("停止采集" if running else "开始采集")
        self.calibrate_btn.setEnabled(connected and running and not status.calibrating)

    def _on_timer_timeout(self) -> None:
        t0 = time.perf_counter()
        self._on_ui_tick()
        if self._ui_timer_active:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            # Qt 在本次回调返回后才绘图。高密度网格为绘图和采集留出时间，
            # 避免上一次绘图刚结束就再次排队。
            status = self._state.get_status_snapshot()
            interval = self._ui_target_interval_ms
            if status.active_channel_count > 32:
                busy = status.calibrating or (status.pending_waveform_blocks or 0) > 8
                interval = 100.0 if busy else 60.0
            delay_ms = max(4, int(round(interval - elapsed_ms)))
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

        active_changed = active_tuple != self._last_heatmap_active
        if active_changed or (now - self._last_heatmap_t) >= 0.10:
            self.heatmap_panel.update_heatmap(rates, active, unit_counts)
            self._last_heatmap_t = now
            self._last_heatmap_active = active_tuple
            if active_changed:
                self._last_raster_t = 0.0

        status = self._state.get_status_snapshot()
        self.channel_grid.set_calibrated(status.is_calibrated)
        if status.total_unit_count != self._last_total_units:
            self._last_total_units = status.total_unit_count
            self._last_hidden_tab_t = 0.0
            self._last_raster_t = 0.0

        self.channel_grid.refresh_from_state(self._state, rates, unit_counts=unit_counts)
        current_tab = self.bottom_tabs.currentWidget()
        refresh_hidden = (now - self._last_hidden_tab_t) >= 0.25
        if refresh_hidden:
            self._last_hidden_tab_t = now
        if current_tab is self.snaps_panel or refresh_hidden:
            self.snaps_panel.refresh_from_state(self._state, rates)
        if (current_tab is self.raster_panel and (now - self._last_raster_t) >= 0.10) or (
            current_tab is not self.raster_panel and refresh_hidden
        ):
            self._last_raster_t = now
            self.raster_panel.refresh_from_state(self._state, active)
        if self._detail_dialogs:
            self._refresh_open_dialogs()

        self.fps_label.setText(f"UI 刷新: {self._fps_ema:.1f} FPS")
        backlog = status.pending_waveform_blocks
        queue = "" if backlog is None else f" · 待处理 {backlog} 块"
        self.latency_label.setText(f"分选计算: {status.avg_batch_latency_ms:.2f} ms/块{queue}")
        self.latency_label.setToolTip(
            f"最近 30 块计算耗时，峰值 {status.peak_block_latency_ms:.2f} ms。"
            f"最近一次校准拟合 {status.fit_duration_ms:.1f} ms。"
            "不含采集、等待后续采样、排队及绘图时间。"
        )
        diagnostics = ""
        if status.stream_gaps or status.layout_switches:
            diagnostics = f" · 异常 {status.stream_gaps} · 换组 {status.layout_switches}"
        if status.dropped_events is None and not status.dropped_count:
            drops = "丢帧数: — · 事件丢弃 —"
        elif status.dropped_events is None:
            drops = f"丢弃条目: {status.dropped_count}"
        else:
            blocks = status.dropped_count - status.dropped_events
            drops = f"丢帧数: {blocks} 块 · 事件丢弃 {status.dropped_events}"
        self.dropped_label.setText(drops + diagnostics)
        self.dropped_label.setToolTip(
            "丢帧数包括覆盖的波形块、坏块及换组丢弃块。事件丢弃单列。"
            "仅提供合计的数据源显示丢弃条目。"
            "异常为时间戳跳变或坏块次数。换组会短暂中断波形，间断可能同时计入异常。"
        )
        self.active_ch_label.setText(
            f"激活通道: {status.active_channel_count} / {status.total_channels}"
        )

        self.calib_progress.setValue(status.calib_progress)
        self.calib_progress.setFormat(self._format_calib_progress_text(status))
        self.calib_progress.setToolTip(status.calib_message)

        status_text = f"校准状态: {status.calib_message}"
        if status.suppressed_artifact_count > 0:
            status_text = f"{status_text} | 已屏蔽伪迹: {status.suppressed_artifact_count}"
        if status.last_error != self._last_displayed_error:
            self._last_displayed_error = status.last_error
            if status.last_error:
                self.heatmap_panel.set_filter_hint(status.last_error, is_error=True)
        if status.last_error:
            status_text = status.last_error
        self.calib_status_label.setToolTip(status_text)
        if status.last_error and len(status_text) > 36:
            status_text = status_text[:35] + "…"
        self.calib_status_label.setText(status_text)

        if status.last_error:
            style_key = "error"
            calib_color = ACCENT_DANGER
        elif status.calibrating:
            style_key = "calibrating"
            calib_color = ACCENT_WARNING
        elif status.is_calibrated:
            style_key = "calibrated"
            calib_color = ACCENT_SUCCESS
        else:
            style_key = "idle"
            calib_color = TEXT_MUTED

        if style_key != self._last_calib_style_key:
            self._last_calib_style_key = style_key
            self.calib_status_label.setStyleSheet(f"color: {calib_color};")

        dropped_warn = status.dropped_count > 0 or status.stream_gaps > 0
        if dropped_warn != self._last_dropped_warn:
            self._last_dropped_warn = dropped_warn
            drop_color = ACCENT_WARNING if dropped_warn else ACCENT_PRIMARY
            self.dropped_label.setStyleSheet(f"color: {drop_color};")

        self._sync_controls_state()

    @staticmethod
    def _format_calib_progress_text(status) -> str:
        if status.calibrating:
            return f"校准 {status.calib_progress}%"
        if status.is_calibrated and status.total_unit_count > 0:
            return f"已校准 {status.total_unit_count}U/{status.calibrated_channel_count}Ch"
        if status.is_calibrated:
            return "已校准 (基线)"
        if "失败" in status.calib_message:
            return "校准失败"
        if "不足" in status.calib_message:
            return "样本不足"
        if "已切换" in status.calib_message:
            return "未校准"
        return status.calib_message

    def closeEvent(self, event) -> None:  # noqa: N802
        self._ui_timer_active = False
        self._ui_timer.stop()
        for dlg in list(self._detail_dialogs.values()):
            dlg.close()
        self._detail_dialogs.clear()
        self._worker.disconnect()
        super().closeEvent(event)


def launch_gui(
    default_source: str = "mock",
    default_sorter: str = "pca_gmm_online",
    default_grid_size: int = 16,
    auto_connect: bool = True,
    auto_start: bool = False,
    rhd_path: str | None = None,
    initial_channel_count: int | None = None,
) -> int:
    """配置 pyqtgraph 与 PySide6 应用并启动主监控窗口。"""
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
        rhd_path=rhd_path,
        initial_channel_count=initial_channel_count,
    )
    # 防止在外部已创建 QApplication 的场景下局部引用被提前垃圾回收
    app._intan_main_window = window  # type: ignore[attr-defined]
    window.show()
    if owns_app:
        return int(app.exec())
    return 0
