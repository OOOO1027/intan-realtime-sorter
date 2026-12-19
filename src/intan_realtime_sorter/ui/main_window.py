"""PySide6 + pyqtgraph 两级联动多通道实时分选监控主窗口。"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QCloseEvent, QDesktopServices, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.export import describe_export, export_session_bundle
from ..core.statistics import EpochSnapshot
from ..core.types import AcquisitionMetadata, ChannelConfig
from ..io import BaseDataSource, RHXClient, RHXConnectionConfig
from ..io.rhx_client import RHXProtocolError
from ..sorting import list_sorters
from ..sorting.catalog import (
    ALGORITHM_CATALOG,
    MODE_CATALOG,
    algorithm_label,
    algorithm_requires_calibration,
    describe_plugin,
    plugin_name_for,
)
from .app_settings import load_settings, save_settings, settings_path
from .app_settings import rhx_endpoint as validate_endpoint
from .channel_detail_dialog import ChannelDetailDialog
from .channel_spike_panel import ChannelSpikePanel
from .heatmap_panel import HeatmapOverviewPanel
from .snaps_panel import TDTSnapsWorkbench
from .state import (
    UIStateStore,
    format_firing_rate,
    select_top_active_channels,
)
from .theme import (
    ACCENT_DANGER,
    ACCENT_PRIMARY,
    ACCENT_SUCCESS,
    ACCENT_WARNING,
    BORDER_COLOR,
    GRADE_NAMES,
    TEXT_MUTED,
    build_light_stylesheet,
)
from .worker import AcquisitionWorker


def _summarize(epoch: EpochSnapshot) -> tuple[dict, dict[int, int]]:
    # 分级第一次读明细时才量噪声。只在后台算一遍，不在每帧每行扫描所有组。
    summary = epoch.summary()
    # 同时建好联合组索引。只看已分选只数主道，不选仅有事件的邻道。
    counts = {}
    for ch, units in epoch.units_by_channel.items():
        count = sum(u.channel_index == ch for u in units)
        if count:
            counts[ch] = count
    return summary, counts


class MainWindow(QMainWindow):
    connect_finished = Signal(int, bool, object, str)
    disconnect_finished = Signal(int, bool, str, bool)
    export_finished = Signal(str, str)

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
        rhx_endpoint: dict | None = None,
    ) -> None:
        super().__init__(parent)
        self._source_factory = source_factory
        self._calib_duration_s = float(calib_duration_s)
        self._grid_size = 32 if int(default_grid_size) == 32 else 16
        self._state = UIStateStore(num_channels=1024, sample_rate_hz=30000.0)
        self._state.set_active_channels(list(range(self._grid_size)))
        self._max_clusters = max(1, int(max_clusters))

        available_sorters = list_sorters()
        registered_names = {item["name"] for item in available_sorters}
        if default_sorter not in registered_names:
            raise KeyError(f"未知或不可在窗口使用的分选插件：{default_sorter!r}")
        initial_algorithm, initial_mode = describe_plugin(default_sorter)
        self._algorithm_key = initial_algorithm
        self._mode = initial_mode
        initial_sorter = plugin_name_for(initial_algorithm, initial_mode)
        self._worker = AcquisitionWorker(
            state=self._state,
            sorter_name=initial_sorter,
            max_clusters=self._max_clusters,
        )

        self._detail_dialogs: dict[int, ChannelDetailDialog] = {}
        self._last_tick_t: float | None = None
        self._fps_ema: float = 0.0
        self._last_calibrating = False
        self._calibration_done = False
        self._last_heatmap_t = 0.0
        self._rate_text = ""
        self._rate_cut = (0, None)
        self._display_revision = -1
        self._epoch: EpochSnapshot | None = None
        self._grades = ThreadPoolExecutor(max_workers=1, thread_name_prefix="DisplayGrades")
        self._pending_summary: tuple[
            int, list[ChannelConfig], EpochSnapshot, Future[tuple[dict, dict[int, int]]]
        ] | None = None
        self._rates = np.full(1024, np.nan)
        self._ranking: list[int] = []
        self._group_counts: dict[int, int] = {}
        self._primary_counts: dict[int, int] = {}
        self._source_name = ""
        self._receipt = ""
        self._stopped_at = ""
        self.export_path: Path | None = None
        self._manual_threshold_uv = -50.0
        self._showing_preset = False
        self._listen_mode = False
        self._auto_connect = auto_connect or auto_start
        self._connect_only = auto_connect and not auto_start
        self._ready_source: AcquisitionMetadata | None = None
        self._op_inflight = False
        self._op_generation = 0
        self._op_thread: threading.Thread | None = None
        self._export_thread: threading.Thread | None = None
        self._closing = threading.Event()
        self._op_label = ""
        self._connection_error = ""
        self._rx_alerted = False
        self._rx_watchdog_enabled = os.environ.get("INTAN_RX_WATCHDOG") == "1"
        self._rx_monitor_stop = threading.Event()
        self._rx_monitor_thread: threading.Thread | None = None
        self._settings = load_settings()
        saved = self._settings.get("rhx_endpoint", {})
        try:
            self._endpoint = validate_endpoint(saved if isinstance(saved, dict) else {})
        except ValueError:
            self._endpoint = validate_endpoint({})
        if rhx_endpoint is not None:
            self._endpoint = validate_endpoint(rhx_endpoint)
        try:
            recv_mb = float(self._settings.get("recv_buffer_mb", 4.0))
        except (TypeError, ValueError):
            recv_mb = 4.0
        recv_mb = min(16.0, max(1.0, float(round(recv_mb))))
        self._recv_buffer_bytes = int(round(recv_mb * 1024 * 1024))

        self.setWindowTitle("Intan 1024 通道实时 Spike 分选监控系统")
        self.resize(1360, 840)
        self.setStyleSheet(build_light_stylesheet())

        self._setup_ui(default_source)

        self._toast = QLabel(self.statusBar())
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
        self.export_finished.connect(self._on_export_finished)

        self._sync_controls_state()

        # 固定 25 FPS（40 ms）UI 刷新定时器
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(40)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start()

        self._update_calibration_controls()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Start the requested connection once the window has been shown."""
        super().showEvent(event)
        if self._auto_connect:
            self._auto_connect = False
            self._listen_mode = True
            QTimer.singleShot(0, self._try_listen_and_start)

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

        # 1. 顶部单行控制栏
        control_bar = QFrame()
        control_bar.setObjectName("ControlBar")
        # 给回放文件名和校准按钮留空间，保持一行控件。
        control_bar.setStyleSheet("QComboBox, QDoubleSpinBox, QSpinBox { padding: 3px 4px; }")
        ctrl_vbox = QVBoxLayout(control_bar)
        ctrl_vbox.setContentsMargins(5, 6, 5, 6)
        ctrl_vbox.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(3)
        row1.addWidget(QLabel("数据源"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("RHX", "rhx")
        self.source_combo.setMinimumWidth(60)
        src_idx = self.source_combo.findData(default_source)
        if src_idx >= 0:
            self.source_combo.setCurrentIndex(src_idx)
        self.source_combo.setToolTip("RHX 是 Intan 采集软件，TCP 是传送波形和事件的网络连接。")
        self.source_combo.setMaximumWidth(232)
        row1.addWidget(self.source_combo)
        self.access_combo = QComboBox()
        self.access_combo.addItems(["只读", "可写"])
        self.access_combo.setToolTip("只读仅查看 RHX 已开输出。可写将更改输出、阈值和端口设置。")
        row1.addWidget(self.access_combo)

        row1.addWidget(QLabel("缓冲区"))
        self.recv_buffer_spin = QDoubleSpinBox()
        self.recv_buffer_spin.setRange(1.0, 16.0)
        self.recv_buffer_spin.setSingleStep(1.0)
        self.recv_buffer_spin.setDecimals(0)
        self.recv_buffer_spin.setValue(self._recv_buffer_bytes / (1024 * 1024))
        self.recv_buffer_spin.setSuffix(" MB")
        self.recv_buffer_spin.setMaximumWidth(96)
        self.recv_buffer_spin.setToolTip("MB 表示兆字节。连接前修改网络接收缓冲区，下次连接生效")
        self.recv_buffer_spin.valueChanged.connect(self._on_recv_buffer_changed)
        row1.addWidget(self.recv_buffer_spin)
        self.network_btn = QPushButton("网络")
        self.network_btn.setStyleSheet("padding: 4px 6px;")
        self.network_btn.clicked.connect(self._edit_endpoint)
        self._show_endpoint()
        row1.addWidget(self.network_btn)

        self.acquire_btn = QPushButton("连接")
        self.acquire_btn.setObjectName("PrimaryButton")
        self.acquire_btn.setToolTip("未连接时点击连接并开始采集；采集中点击断开并停止")
        self.acquire_btn.clicked.connect(self._on_acquire_clicked)
        row1.addWidget(self.acquire_btn)

        self.clear_btn = QPushButton("清除数据")
        self.clear_btn.setToolTip(
            "封存旧分段供导出，开启新分段并清空当前显示、模板和模型"
            "（不影响连接和采集）；自动阈值下会重置阈值并重新估计，手动阈值下保留当前阈值"
        )
        self.clear_btn.clicked.connect(self._on_clear_data_clicked)
        row1.addWidget(self.clear_btn)

        row1.addWidget(self._make_vsep())

        row1.addWidget(QLabel("全局默认阈值"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(-500.0, -5.0)
        self.threshold_spin.setSingleStep(5.0)
        self.threshold_spin.setDecimals(1)
        self.threshold_spin.setValue(-50.0)
        self.threshold_spin.setSuffix(" µV")
        self.threshold_spin.valueChanged.connect(self._on_threshold_changed)
        row1.addWidget(self.threshold_spin)

        self.auto_threshold_check = QCheckBox("自动阈值")
        self.auto_threshold_check.setChecked(True)
        self.auto_threshold_check.setToolTip(
            "用每道连续一秒的中位绝对偏差估计噪声，关闭后使用手动阈值。\n"
            "可写时估一次写入 RHX，之后固定。重开自动、改倍数、清除或校准时重估。\n"
            "只读、回放和仿真时每秒随噪声更新，只用于本软件检峰。"
        )
        self._threshold_help = self.auto_threshold_check.toolTip() + (
            "\nµV 表示微伏。手动时是全局默认，自动时显示各道估计值的中位数。"
            "独立设置的通道不跟随全局调整。"
        )
        self.auto_threshold_check.toggled.connect(self._on_auto_threshold_toggled)
        row1.addWidget(self.auto_threshold_check)

        self.multiplier_combo = QComboBox()
        self.multiplier_combo.setToolTip(
            "σ 表示噪声大小。自动取负 4.5 或 3.5 倍，取消自动后手动调整。"
        )
        self.multiplier_combo.addItem("−4.5σ", 4.5)
        self.multiplier_combo.addItem("−3.5σ", 3.5)
        self.multiplier_combo.currentIndexChanged.connect(
            lambda _: self._on_auto_threshold_toggled(self.auto_threshold_check.isChecked())
        )
        row1.addWidget(self.multiplier_combo)
        self.auto_threshold_label = QLabel("滚动 4.5σ · 等待电压", control_bar)
        self.auto_threshold_label.setObjectName("MutedLabel")
        # 不放进布局：自动阈值的范围信息改放到复选框工具提示里，避免它出现时把顶栏撑宽
        self.auto_threshold_label.hide()
        self.threshold_spin.setEnabled(not self.auto_threshold_check.isChecked())

        self.artifact_reject_check = QCheckBox("抑制同步伪迹")
        self.artifact_reject_check.setChecked(False)
        self.artifact_reject_check.setToolTip(
            "相同或相邻 0.5 ms 箱内，至少一半有效道且不少于 8 道电压同步跳变 ≥100 µV。\n"
            "关闭时只标记，开启后剔除峰并扣除时长。切换会新开分段。"
        )
        self.artifact_reject_check.toggled.connect(self._on_artifact_rejection_toggled)
        row1.addWidget(self.artifact_reject_check)

        row1.addWidget(self._make_vsep())

        row1.addWidget(QLabel("分选算法"))
        self.sorter_combo = QComboBox()
        for item in ALGORITHM_CATALOG:
            self.sorter_combo.addItem(item["label"], item["key"])
        sorter_idx = self.sorter_combo.findData(self._algorithm_key)
        if sorter_idx < 0:
            self.sorter_combo.addItem(algorithm_label(self._algorithm_key), self._algorithm_key)
            sorter_idx = self.sorter_combo.count() - 1
        self.sorter_combo.setCurrentIndex(sorter_idx)
        self.sorter_combo.currentIndexChanged.connect(self._on_sorter_changed)
        self.sorter_combo.setMinimumWidth(90)
        self.sorter_combo.setToolTip(
            "PCA 主成分分析，提取波形特征。GMM 高斯混合模型，按特征分组。"
            "K-means 按距离聚类，EM 迭代估计分组参数。"
        )
        row1.addWidget(self.sorter_combo)

        row1.addWidget(QLabel("模式"))
        self.mode_combo = QComboBox()
        for key, label in MODE_CATALOG:
            self.mode_combo.addItem(label, key)
        mode_idx = self.mode_combo.findData(self._mode)
        if mode_idx >= 0:
            self.mode_combo.setCurrentIndex(mode_idx)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.mode_combo.setMinimumWidth(80)
        row1.addWidget(self.mode_combo)

        self.max_clusters_label = QLabel("最大聚类数")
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
        self.calibrate_btn.setFixedWidth(112)
        self.calibrate_btn.setToolTip("校准进度会直接显示在该按钮上")
        self.calibrate_btn.clicked.connect(self._on_calibrate_clicked)
        row1.addWidget(self.calibrate_btn)
        row1.addStretch(1)

        ctrl_vbox.addLayout(row1)
        root_layout.addWidget(control_bar)
        self.network_notice = QLabel()
        self.network_notice.setWordWrap(True)
        self.network_notice.setTextFormat(Qt.PlainText)
        self.network_notice.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.network_notice.setStyleSheet(
            "background: #533904; color: #FFF1C2; padding: 6px 10px; font-weight: bold;"
        )
        self.network_notice.hide()
        root_layout.addWidget(self.network_notice)

        self.source_label = QLabel()
        self.source_label.setTextFormat(Qt.PlainText)
        self.source_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.grade_label = QLabel()
        self.grade_label.setStyleSheet(f"color: {ACCENT_WARNING}; font-weight: 600;")
        self.grade_label.hide()
        reception = QHBoxLayout()
        reception.addWidget(self.source_label, 1)
        self.band_label = QLabel("检测频带 待连接")
        self.warmup_label = QLabel("预热 待开始")
        self.warmup_label.setToolTip("等待滤波稳定及首次有效噪声估计。估计失败时等待下一秒。")
        reception.addWidget(self.band_label)
        reception.addSpacing(10)
        reception.addWidget(self.warmup_label)
        reception.addWidget(self.grade_label)

        results = QHBoxLayout()
        self.coverage_label = QLabel()
        self.coverage_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        self.groups_btn = QPushButton("0 组  ·  合格 0  ▾")
        self.groups_btn.setObjectName("PrimaryButton")
        self.groups_btn.setStyleSheet("font-size: 13px; padding: 1px 12px;")
        self.groups_btn.setToolTip("点开六类去向。合格指良好分离的候选组，未分组的峰不算一组。")
        self.groups_btn.setCheckable(True)
        self.groups_btn.toggled.connect(self.grade_label.setVisible)
        self.rate_label = QLabel()
        self.rate_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        self.rate_label.setToolTip(
            "Hz（赫兹）是每秒次数。仅计阻抗正常且无持续波形异常的道。"
            "一条道上有效计算一秒是一个通道秒。检出总数含未分组峰。"
        )
        results.addWidget(self.coverage_label)
        results.addSpacing(12)
        results.addWidget(self.groups_btn)
        results.addSpacing(12)
        results.addWidget(self.rate_label)
        results.addStretch()
        root_layout.addLayout(results)

        # 2. 逐通道行视图与 TDT 共用页签右侧的操作按钮。
        self.grid_size_combo = QComboBox()
        self.grid_size_combo.addItem("16 通道", 16)
        self.grid_size_combo.addItem("32 通道", 32)
        grid_idx = self.grid_size_combo.findData(self._grid_size)
        if grid_idx >= 0:
            self.grid_size_combo.setCurrentIndex(grid_idx)
        self.grid_size_combo.currentIndexChanged.connect(self._on_grid_size_changed)

        self.heatmap_panel = HeatmapOverviewPanel()
        self.heatmap_panel.setMinimumWidth(330)
        self.heatmap_panel.setMaximumWidth(510)
        self.heatmap_panel.set_channels_metadata(self._state.channels)
        self.heatmap_panel.set_grid_size(self._grid_size)
        self.heatmap_panel.channelsSelected.connect(self._apply_active_channels)
        self.heatmap_panel.topNRequested.connect(self._on_top_n_requested)
        self.heatmap_panel.sortedOnlyRequested.connect(self._on_sorted_only_requested)
        self.heatmap_panel.resetChannelsRequested.connect(self._on_reset_channels_requested)

        self.heatmap_panel.snapsRequested.connect(self._open_snaps)
        self.spike_panel = ChannelSpikePanel()
        self.spike_panel.set_channels_metadata(self._state.channels)
        self.spike_panel.set_channels(self._state.get_active_channels())
        self.spike_panel.channelDoubleClicked.connect(self._open_channel_detail)
        # 「网格通道」下拉框放入「逐通道 Spike 视图」标题栏
        grid_label = QLabel("网格通道：")
        self.spike_panel.setToolTip("灰白为原始波形，彩色为分组。双击波形看详情")
        self.spike_panel.add_header_widgets(grid_label, self.grid_size_combo)

        self.row_view_page = QSplitter(Qt.Orientation.Horizontal)
        self.row_view_page.setObjectName("RowViewPage")
        self.row_view_page.addWidget(self.heatmap_panel)
        self.row_view_page.addWidget(self.spike_panel)
        self.row_view_page.setStretchFactor(0, 1)
        self.row_view_page.setStretchFactor(1, 4)
        self.row_view_page.setSizes([370, 970])

        self.snaps_panel = TDTSnapsWorkbench()
        active = self._state.get_active_channels()
        self.snaps_panel.set_channel(active[0] if active else 0)
        self.snaps_panel.set_threshold_uv(self.threshold_spin.value())
        self.snaps_panel.set_show_unsorted(True)
        self.right_tabs = QTabWidget()
        self.right_tabs.setObjectName("RightTabs")
        self.right_tabs.addTab(self.row_view_page, "逐通道行视图")
        self.right_tabs.addTab(self.snaps_panel, "TDT Snaps")
        self.right_tabs.setTabToolTip(1, "TDT Snaps 是独立的单通道波形和分组查看器。")
        self.snaps_panel.join_btn.clicked.connect(self._join_snaps)
        self.snaps_panel.plus_btn.clicked.connect(lambda: self._adjust_threshold(5))
        self.snaps_panel.minus_btn.clicked.connect(lambda: self._adjust_threshold(-5))
        self.snaps_panel.follow_btn.clicked.connect(
            lambda: self._set_override(self.snaps_panel.focused_channel)
        )
        self.right_tabs.currentChanged.connect(self._on_right_tab_changed)
        actions = QWidget()
        buttons = QHBoxLayout(actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        self.prep_btn = prep = QPushButton("预处理")
        prep.setToolTip("更改屏蔽、50 Hz 陷波或参考会开始新段，已算结果仍可导出。")
        menu = QMenu(prep)
        for label, key in (
            ("屏蔽坏道", "mask_bad_channels"),
            ("50 Hz 奇次谐波陷波", "harmonic_notch"),
            ("好道中位数参考", "car"),
        ):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(partial(self._change_preprocessing, key, action))
        menu.addSeparator()
        self.import_map_action = menu.addAction("导入构型映射表…")
        self.import_map_action.triggered.connect(self._import_channel_map)
        self.remove_map_action = menu.addAction("移除构型映射表")
        self.remove_map_action.setEnabled(False)
        self.remove_map_action.triggered.connect(lambda: self._change_channel_map(None))
        menu.addSeparator()
        menu.addAction("改变以上选项将开始新段").setEnabled(False)
        self.mode_combo.setToolTip("四通道联合 · 按编号相邻假定。可在预处理中导入构型表。")
        prep.setMenu(menu)
        self.export_btn = QPushButton("导出")
        self.export_btn.setToolTip("导出整个会话，含清除前的分段。保存前可查看各段范围。")
        self.export_btn.clicked.connect(self._on_export_clicked)
        self.overrides_btn = QPushButton("独立 0 道")
        self.overrides_btn.setEnabled(False)
        self.overrides_btn.clicked.connect(lambda: self._set_override(None))
        buttons.addWidget(self.overrides_btn)
        buttons.addWidget(prep)
        buttons.addWidget(self.export_btn)
        self.right_tabs.setCornerWidget(actions)
        root_layout.addWidget(self.right_tabs, stretch=1)

        root_layout.addLayout(reception)

        # 3. 底部状态栏
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.folder_btn = QPushButton("打开目录")
        self.folder_btn.clicked.connect(self._open_export)
        self.folder_btn.hide()
        self.connection_label = QLabel("已断开")
        self.connection_label.setMaximumWidth(360)
        status_bar.addPermanentWidget(self.connection_label, 1)
        status_bar.addPermanentWidget(self.folder_btn)
        self.fps_label = QLabel("UI 刷新: 0.0 FPS")
        self.fps_label.setToolTip("UI 是界面。FPS 表示每秒刷新回调次数，不代表每条曲线的更新次数。")
        self.latency_label = QLabel("批计算耗时: 0.00 ms")
        self.latency_label.setToolTip("ms 表示毫秒。只计每批计算，不含绘制和等候。")
        self.dropped_label = QLabel("丢帧数: 0")
        self.artifact_label = QLabel("伪迹抑制 0 次 · 0 峰 · 0.00 ms")
        self.active_ch_label = QLabel(f"激活通道: {self._grid_size} / 1024")
        self.calib_status_label = QLabel("校准状态: 未校准")

        for widget in (
            self.fps_label,
            self.latency_label,
            self.dropped_label,
            self.artifact_label,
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

    def _show_endpoint(self) -> None:
        self.network_btn.setToolTip(
            "RHX 地址 {host} · 命令 {command_port} · 波形 {waveform_port} · 事件 {spike_port}"
            .format(**self._endpoint)
        )

    def _edit_endpoint(self) -> None:
        dialog = QDialog(self)
        dialog.setObjectName("network_dialog")
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle("RHX 网络设置")
        form = QFormLayout(dialog)
        host = QLineEdit(self._endpoint["host"])
        host.setMinimumWidth(230)
        form.addRow("地址或主机名", host)
        ports = {}
        for key, label in (
            ("command_port", "命令端口"),
            ("waveform_port", "波形端口 · HIGH"),
            ("spike_port", "事件端口 · SPK"),
        ):
            spin = QSpinBox()
            spin.setObjectName(key)
            spin.setRange(1, 65535)
            spin.setValue(self._endpoint[key])
            ports[key] = spin
            form.addRow(label, spin)
        error = QLabel()
        error.hide()
        form.addRow(error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        form.addRow(buttons)

        def save() -> None:
            try:
                values = {k: spin.value() for k, spin in ports.items()}
                endpoint = validate_endpoint({"host": host.text(), **values})
            except ValueError as exc:
                error.setText(str(exc))
                error.show()
                return
            settings = {**self._settings, "rhx_endpoint": endpoint}
            if not save_settings(settings):
                error.setText("无法保存网络设置，请检查设置目录。")
                error.show()
                return
            self._settings, self._endpoint = settings, endpoint
            self._show_endpoint()
            dialog.accept()

        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(save)
        dialog.open()

    def _make_source(self, key: str, read_only: bool, buffer_bytes: int) -> BaseDataSource:
        if self._source_factory is not None:
            source = self._source_factory(key)
        elif key == "rhx":
            source = RHXClient(RHXConnectionConfig(**self._endpoint))
        else:
            raise ValueError(f"未知数据源类型：{key}")
        if isinstance(source, RHXClient):
            source.config.read_only = read_only
        if hasattr(source, "set_recv_buffer_bytes"):
            source.set_recv_buffer_bytes(buffer_bytes)
        return source

    def connect_source(self, silent: bool = False) -> bool:
        """连接当前选中的数据源。"""
        source_key = str(self.source_combo.currentData() or "rhx")
        try:
            self._connection_error = ""
            source = self._make_source(
                source_key, self.access_combo.currentIndex() == 0, self._recv_buffer_bytes
            )
            defer = bool(self._source_name)
            meta = self._worker.connect(source, defer_display=defer)
        except NotImplementedError as exc:
            self._connection_error = str(exc)
            self._report_error("数据源暂未实现", str(exc), show_popup=not silent)
            self._sync_controls_state()
            return False
        except Exception as exc:
            self._worker.disconnect()
            self._connection_error = str(exc)
            self._report_error(
                "连接数据源失败", f"无法连接 {source_key}：{exc}", show_popup=not silent
            )
            self._sync_controls_state()
            return False

        if not defer:
            self._show_source(meta)
        return True

    def _show_source(self, meta: AcquisitionMetadata) -> None:
        for dialog in list(self._detail_dialogs.values()):
            dialog.close()
        self._new_display_source()
        self.setWindowTitle(f"Intan {meta.num_channels} 通道实时 Spike 分选监控系统")
        self.heatmap_panel.set_channels_metadata(meta.channels)
        self.spike_panel.set_channels_metadata(meta.channels)
        self._apply_active_channels(self._worker.active_channels[: self._grid_size])
        self.heatmap_panel.set_filter_hint(
            f"命令已连 {meta.source_name}（{meta.num_channels} 道 @ {meta.sample_rate_hz:.0f} Hz）"
        )
        self._start_rx_monitor()
        self._show_toast(f"命令已连 {meta.source_name}（{meta.num_channels} 通道）")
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
        self._stop_rx_monitor()
        self._listen_mode = False
        self._listen_timer.stop()
        cleared = self._disconnect_and_collect_clear()
        self._sync_threshold_controls()
        if cleared:
            self._finish_clear_data()
        self._refresh_overrides()
        self._connection_error = self._worker.disconnect_notice
        message = self._connection_error or "已断开数据源连接"
        self.heatmap_panel.set_filter_hint(message, is_error=bool(self._connection_error))
        self._show_toast(message, success=not self._connection_error)
        self._sync_controls_state()

    def start_acquisition(self, silent: bool = False) -> bool:
        try:
            if meta := self._worker.start_acquisition():
                self._show_source(meta)
        except Exception as exc:
            self._worker.disconnect()
            self._connection_error = str(exc)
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
        self._connect_only = False
        if (
            self._worker.is_running
            or self._listen_mode
            or self._worker.rx_stats().get("stream_error")
        ):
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
        self.connection_label.setText(label)
        self.heatmap_panel.set_filter_hint("正在连接" if label == "连接中…" else label)
        self._set_connection_controls_enabled(False)
        self.access_combo.setEnabled(False)
        self.network_btn.setEnabled(False)
        self.network_notice.hide()
        self.acquire_btn.setEnabled(False)
        self.acquire_btn.setText(label)
        self.clear_btn.setEnabled(False)
        self.auto_threshold_check.setEnabled(False)
        self.multiplier_combo.setEnabled(False)
        self.threshold_spin.setEnabled(False)
        return self._op_generation

    def _set_connection_controls_enabled(self, enabled: bool) -> None:
        # 这些入口会读取或修改本次连接的配置，连接和断开期间均不等待控制锁。
        for widget in (
            self.sorter_combo, self.mode_combo, self.max_clusters_spin, self.calibrate_btn,
            self.artifact_reject_check, self.prep_btn, self.grid_size_combo, self.recv_buffer_spin,
            self.heatmap_panel, self.right_tabs,
        ):
            widget.setEnabled(enabled)

    def _start_connect_task(self) -> None:
        if self._op_inflight:
            return
        source_key = str(self.source_combo.currentData() or "rhx")
        buffer_bytes = int(self._recv_buffer_bytes)
        gen = self._begin_op("连接中…")
        self._op_thread = threading.Thread(
            target=self._connect_worker,
            args=(gen, source_key, buffer_bytes, self.access_combo.currentIndex() == 0,
                  self._connect_only, self._ready_source),
            name="RHXConnectTask",
            daemon=True,
        )
        self._op_thread.start()

    def _connect_worker(
        self, gen: int, source_key: str, buffer_bytes: int, read_only: bool = True,
        connect_only: bool = False, ready: AcquisitionMetadata | None = None,
    ) -> None:
        """后台执行连接 + 启动采集；不触碰任何 Qt 控件。"""
        meta = None
        failure = None
        error = ""
        try:
            if ready is not None and self._worker.is_connected:
                meta = ready
            else:
                source = self._make_source(source_key, read_only, buffer_bytes)
                if not self._closing.is_set():
                    meta = self._worker.connect(source, defer_display=not connect_only)
            if meta is not None and not connect_only and not self._closing.is_set():
                self._worker.start_acquisition()
        except Exception as exc:
            meta = None
            failure = type(exc)
            error = str(exc)
            try:
                self._worker.disconnect()
                if self._worker.disconnect_notice:
                    error += "；" + self._worker.disconnect_notice
            except Exception as cleanup:
                error += f"；断开失败：{cleanup}"
        self.connect_finished.emit(gen, meta is not None, meta or failure, error)

    def _start_disconnect_task(self) -> None:
        if self._op_inflight:
            return
        self._ready_source = None
        gen = self._begin_op("正在恢复 RHX 设置…" if self._closing.is_set() else "断开中…")
        self._op_thread = threading.Thread(
            target=self._disconnect_worker, args=(gen,), name="RHXDisconnectTask", daemon=True
        )
        self._op_thread.start()

    def _disconnect_and_collect_clear(self) -> bool:
        # disconnect 等控制线程退出后会摘掉队列。只交回完成的清除，撤销的排队项不清屏。
        controls = self._worker.controls
        self._worker.disconnect()
        return controls is not None and controls.results().get("clear") == ""

    def _disconnect_worker(self, gen: int) -> None:
        error = ""
        cleared = False
        try:
            cleared = self._disconnect_and_collect_clear()
            error = self._worker.disconnect_notice
            self._stop_rx_monitor()
        except Exception as exc:
            error = str(exc)
        self.disconnect_finished.emit(gen, not error, error, cleared)

    def _on_connect_finished(self, gen: int, ok: bool, meta: object, message: str) -> None:
        if gen != self._op_generation:
            return
        self._op_inflight = False
        if self._closing.is_set():
            if self._worker.controls is not None:
                self._start_disconnect_task()
            else:
                self._finish_close(message)
            return
        self._set_connection_controls_enabled(True)
        self.acquire_btn.setEnabled(True)
        self._connection_error = message
        self._ready_source = None
        if not ok or meta is None:
            if meta is RHXProtocolError:
                self._listen_mode = False
                self._listen_timer.stop()
                self.heatmap_panel.set_filter_hint("请检查 RHX 网络设置", is_error=True)
            else:
                self.heatmap_panel.set_filter_hint(f"连接或启动失败：{message}", is_error=True)
            if self._listen_mode:
                self._listen_timer.start(1000)
            self._sync_controls_state()
            return
        self._listen_mode = False
        self._listen_timer.stop()
        if self._connect_only:
            self._ready_source = meta
        self._show_source(meta)

    def _on_disconnect_finished(self, gen: int, ok: bool, message: str, cleared: bool) -> None:
        if gen != self._op_generation:
            return
        self._op_inflight = False
        if self._closing.is_set():
            self._finish_close(message)
            return
        self._set_connection_controls_enabled(True)
        self.acquire_btn.setEnabled(True)
        self._listen_mode = False
        self._listen_timer.stop()
        self._sync_threshold_controls()
        if cleared:
            self._finish_clear_data()
        self._refresh_overrides()
        self._connection_error = message
        self.heatmap_panel.set_filter_hint(message or "已断开数据源连接", is_error=not ok)
        self._show_toast(message or "已断开数据源连接", success=ok)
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
        show_max_clusters = self._algorithm_key in ("pca_kmeans", "calibrated_kmeans")
        self.max_clusters_label.setVisible(show_max_clusters)
        self.max_clusters_spin.setVisible(show_max_clusters)

    def _update_calibration_controls(self) -> None:
        requires = self._current_requires_calibration()
        # 先处理「最大聚类数」控件的显隐，再显示/隐藏「校准分选」按钮：
        # 避免切换算法的一瞬间两组控件同时可见，把顶栏最小宽度撑大导致窗口被拉宽。
        self._update_algorithm_controls()
        self.calibrate_btn.setVisible(requires)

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

    def _reject_busy_selection(self, combo: QComboBox, current: str | int) -> bool:
        # 控件禁用前已经排队的信号仍可到达，退回本次连接实际采用的配置。
        if not self._op_inflight:
            return False
        with QSignalBlocker(combo):
            combo.setCurrentIndex(combo.findData(current))
        return True

    def _on_sorter_changed(self) -> None:
        if self._reject_busy_selection(self.sorter_combo, self._algorithm_key):
            return
        self._algorithm_key = str(self.sorter_combo.currentData() or "pca_gmm")
        self._apply_sorter_selection()

    def _on_mode_changed(self) -> None:
        if self._reject_busy_selection(self.mode_combo, self._mode):
            return
        self._mode = str(self.mode_combo.currentData() or "single")
        self._apply_sorter_selection()

    def _on_max_clusters_changed(self, value: int) -> None:
        if self._op_inflight:
            with QSignalBlocker(self.max_clusters_spin):
                self.max_clusters_spin.setValue(self._max_clusters)
            return
        self._max_clusters = max(1, int(value))
        self._worker.set_max_clusters(self._max_clusters)
        self.heatmap_panel.set_filter_hint(
            f"最大聚类数已设为 {self._max_clusters}；模板模式请手动点击校准分选"
        )

    def _on_calibrate_clicked(self) -> None:
        if self._op_inflight or not self._current_requires_calibration():
            return
        # 点击「校准完成」或「校准分选」后按钮先恢复为「校准分选」，再开始新一轮校准
        self._calibration_done = False
        self.calibrate_btn.setText("校准分选")
        try:
            self._worker.request_calibration(duration_s=self._calib_duration_s, min_blocks=12)
        except Exception as exc:
            self._report_error("无法启动校准", str(exc))
            return
        self._sync_controls_state()

    def _confirm_export(self, text: str) -> bool:
        if len(text) < 700 and text.count("\n") < 12:
            return (
                QMessageBox.question(
                    self,
                    "确认导出",
                    text,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                == QMessageBox.StandardButton.Yes
            )
        # 多分段或全阵列通道表要可滚动，不能把确认按钮挤出屏幕。
        dialog = QDialog(self)
        dialog.setWindowTitle("确认导出")
        layout = QVBoxLayout(dialog)
        preview = QPlainTextEdit(text, dialog)
        preview.setReadOnly(True)
        layout.addWidget(preview)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(720, 460)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        return accepted

    def _on_export_clicked(self) -> None:
        try:
            report = self._state.statistics_copy()
            if not report.epochs and not report.pending:
                self.statusBar().showMessage("暂无可导出的数据", 4000)
                return
            if not self._confirm_export(describe_export(report)):
                return
        except (OSError, ValueError) as exc:
            self._report_error("导出失败", str(exc))
            return
        folder = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if not folder:
            return
        self.export_btn.setEnabled(False)
        self.export_btn.setText("导出中")

        def write() -> None:
            try:
                path = Path(mkdtemp(dir=folder, prefix=f"session_{report.session_id}_"))
                export_session_bundle(path, report)
            except Exception as exc:
                self.export_finished.emit("", str(exc))
            else:
                self.export_finished.emit(str(path), f"已导出 {len(report.epochs)} 段")

        self._export_thread = threading.Thread(target=write, name="SessionExport")
        self._export_thread.start()

    def _on_export_finished(self, folder: str, message: str) -> None:
        self.export_btn.setEnabled(True)
        self.export_btn.setText("导出")
        if not folder:
            self._report_error("导出失败", message)
            return
        self.export_path = Path(folder)
        self.folder_btn.setToolTip(folder)
        self.folder_btn.show()
        self.statusBar().showMessage(f"{message} · {self.export_path.name}", 8000)

    def _open_export(self) -> None:
        if self.export_path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.export_path)))

    def _on_clear_data_clicked(self) -> None:
        if self._op_inflight:
            return
        self.worker.reset_data()
        if self.worker.controls is not None:
            self._show_threshold_status("清除中，等待读回")
            self._sync_controls_state()
            return
        self._finish_clear_data()

    def _finish_clear_data(self) -> None:
        for dlg in list(self._detail_dialogs.values()):
            dlg.close()
        self._detail_dialogs.clear()
        auto_threshold = self.auto_threshold_check.isChecked()
        if auto_threshold and self.worker.controls is None:
            # 自动阈值：回到初始阈值，让后台按清除后的新数据重新估计；
            # 手动阈值下则保留用户当前设置，不清除时也不改动。
            self._set_threshold_display(self._manual_threshold_uv)
        self._last_calibrating = False
        self.spike_panel.reset_data()
        self.snaps_panel.reset_data()
        self._refresh_rate_summary()
        self._refresh_auto_threshold_label()
        if self.worker.thresholds_deferred:
            hint = toast = "已清除当前数据，阈值预设下次开始时生效"
        elif auto_threshold and self.worker.controls is not None:
            hint = toast = "已清除当前数据，按 RHX 读回值启动自动阈值重估"
        elif auto_threshold:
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
        if self._op_inflight:
            with QSignalBlocker(self.recv_buffer_spin):
                self.recv_buffer_spin.setValue(self._recv_buffer_bytes / (1024 * 1024))
            return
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
        """Keep operation feedback below the plots without covering the controls."""
        self._toast.setText(text)
        self._toast_timer.start(int(duration_ms))
        self.statusBar().showMessage(text if success else f"提示 · {text}", int(duration_ms))

    def _sync_threshold_controls(self) -> None:
        settings = self._worker.threshold_settings
        enabled, multiplier = settings.automatic, settings.multiplier
        self._showing_preset = self._worker.thresholds_deferred
        with QSignalBlocker(self.auto_threshold_check), QSignalBlocker(self.multiplier_combo):
            self.auto_threshold_check.setChecked(enabled)
            self.multiplier_combo.setCurrentIndex(self.multiplier_combo.findData(multiplier))
        editable = self._can_edit_thresholds()
        self.multiplier_combo.setEnabled(editable and enabled)
        self.threshold_spin.setEnabled(editable and not enabled)
        self._manual_threshold_uv = settings.manual_uv
        self._refresh_auto_threshold_label()
        if not self._showing_preset:
            self.snaps_panel.set_threshold_uv(self.threshold_spin.value())

    def _receive_controls(self) -> None:
        controls = self._worker.controls
        if controls is None or self._op_inflight:
            return
        for action, error in controls.results().items():
            if error:
                self._report_error("控制失败", error, show_popup=False)
            if action == "channels":
                self.spike_panel.set_channels(self._worker.active_channels)
                self._refresh_auto_threshold_label()
            else:
                self._sync_threshold_controls()
                self._refresh_overrides()
                if action == "clear" and not error:
                    self._finish_clear_data()
                warning = self._worker.rx_stats().get("threshold_warning")
                if warning:
                    self._show_toast(self._threshold_notice(warning), success=False)

    def _threshold_notice(self, warning: str, prefix: str = "提示") -> str:
        """Keep long readback lists in the tooltip of the fixed-width status area."""
        label = self.connection_label
        if label.fontMetrics().horizontalAdvance(f"{prefix} · {warning}") <= label.maximumWidth():
            return warning
        count = warning.count("未确认")
        message = f"{count} 道阈值未确认" if count else "阈值读回不一致"
        return f"{message} · 悬停查看各道"

    def _on_threshold_changed(self, value: float) -> None:
        if self._op_inflight or self.auto_threshold_check.isChecked():
            return
        if not self._can_edit_thresholds():
            self._sync_threshold_controls()
            return
        if self._worker.thresholds_deferred:
            self._worker.set_global_threshold(value)
            self._sync_threshold_controls()
            return
        if controls := self._worker.controls:
            controls.submit("threshold", partial(self._worker.set_global_threshold, value))
            self._show_threshold_status("阈值等待读回")
            return
        self._manual_threshold_uv = float(value)
        self._worker.set_global_threshold(value)
        self._show_threshold_status("")
        warning = self._worker.rx_stats().get("threshold_warning")
        self._show_toast(warning or f"本地阈值：{value:.0f} µV", success=not warning)
        ch = self.snaps_panel.focused_channel
        self.snaps_panel.set_threshold_uv(self._state.get_channel_threshold(ch, value))

    def _set_threshold_display(self, value: float) -> None:
        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(float(value))
        self.threshold_spin.blockSignals(False)

    def _on_auto_threshold_toggled(self, checked: bool) -> None:
        if self._op_inflight:
            return
        if not self._can_edit_thresholds():
            self._sync_threshold_controls()
            return
        self.multiplier_combo.setEnabled(checked)
        self.threshold_spin.setEnabled(not checked)
        multiplier = self.multiplier_combo.currentData()
        if self._worker.thresholds_deferred:
            self._worker.set_auto_threshold(checked, multiplier)
            self._sync_threshold_controls()
            return
        if controls := self._worker.controls:
            controls.submit(
                "threshold", partial(self._worker.set_auto_threshold, checked, multiplier)
            )
            self._show_threshold_status("阈值等待读回")
            return
        self._worker.set_auto_threshold(bool(checked), multiplier)
        self._refresh_auto_threshold_label()

    def _show_threshold_status(self, text: str) -> None:
        self.auto_threshold_label.setText(text)
        self.threshold_spin.setToolTip(text)
        tip = f"{text}\n{self._threshold_help}" if text else self._threshold_help
        self.auto_threshold_check.setToolTip(tip)

    def _refresh_auto_threshold_label(self) -> None:
        if self._worker.thresholds_deferred:
            if not self.auto_threshold_check.isChecked():
                self._set_threshold_display(self._manual_threshold_uv)
            self._show_threshold_status("下次开始时生效")
            return
        controls = self._worker.controls
        if controls and (controls.is_busy("threshold") or controls.is_busy("clear")):
            return
        automatic = self.auto_threshold_check.isChecked()
        if not automatic and not controls:
            self._set_threshold_display(self._manual_threshold_uv)
            self._show_threshold_status("")
            return
        missing = set()
        if controls:
            missing = set(self._worker.rx_stats()["threshold_unconfirmed"])
            values = {
                ch: self._state.get_channel_threshold(ch)
                for ch in self._worker.active_channels if ch not in missing
            }
        else:
            values = self._worker.auto_threshold_values
        mode = "手动阈值"
        if automatic:
            kind = "自动" if controls else "滚动"
            mode = f"{kind} {self.multiplier_combo.currentData()}σ"
        if not values:
            if missing:
                self._set_threshold_display(self._manual_threshold_uv)
            text = mode + (" · 未确认" if missing else " · 等待电压")
            self._show_threshold_status(text)
            return
        vals = sorted(values.values())
        lo, hi = vals[0], vals[-1]
        n = len(vals)
        median = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
        self._set_threshold_display(median)
        level = f"{lo:.0f} ~ {hi:.0f}" if automatic or lo != hi else f"{lo:.0f}"
        text = f"{mode} · {level} µV"
        if missing:
            text += f" · {len(missing)} 道未确认"
        self._show_threshold_status(text)

    def _new_display_source(self) -> None:
        dev = self.source_combo.currentData() == "devtools"
        source = self.source_combo.currentText().split(" · ")
        if dev and len(source) > 1:
            mode = "只读文件" if source[0] == "回放" else "可调观察"
            self._source_name = f"{source[0]} · {source[1]} · {mode}"
        else:
            label = self._worker.source_label()
            self._source_name = f"{label} · {self.access_combo.currentText()} · 录盘未知"
        self._stopped_at = ""
        self._last_heatmap_t = 0
        self._receipt = ""
        self._epoch = self.spike_panel.epoch = None
        self._ranking = []
        self._rates = np.full(len(self._state.channels), np.nan)
        self.snaps_panel.reset_data()
        self.snaps_panel.set_channel(
            self._worker.active_channels[0] if self._worker.active_channels else 0
        )
        self._refresh_overrides()

    def _import_channel_map(self) -> None:
        if self._op_inflight:
            return
        path, _ = QFileDialog.getOpenFileName(self, "导入构型映射表", "", "CSV (*.csv)")
        if path:
            self._change_channel_map(Path(path))

    def _change_channel_map(self, path: Path | None) -> None:
        if self._op_inflight:
            return
        try:
            result = self._worker.set_channel_map(path)
        except (OSError, ValueError) as exc:
            self._report_error("构型导入失败", str(exc))
            return
        self.remove_map_action.setEnabled(path is not None)
        basis = f"构型映射表 · {path.name}" if path else "按编号相邻假定"
        self.mode_combo.setToolTip(f"四通道联合 · {basis}")
        self._refresh_rate_summary()
        self._refresh_open_dialogs()
        if self.right_tabs.currentWidget() is self.snaps_panel:
            self._refresh_snaps()
        self.statusBar().showMessage(f"{basis} · {result}", 6000)

    def _reject_busy_toggle(self, control: QAction | QCheckBox, checked: bool) -> bool:
        if not self._op_inflight:
            return False
        with QSignalBlocker(control):
            control.setChecked(not checked)
        return True

    def _change_preprocessing(self, key: str, action: QAction, checked: bool) -> None:
        if self._reject_busy_toggle(action, checked):
            return
        self._worker.set_preprocessing(**{key: checked})
        self._last_heatmap_t = 0
        self.statusBar().showMessage("预处理已变更，开始新段。之前的结果仍可导出。", 5000)

    def _adjust_threshold(self, delta: float) -> None:
        if self._op_inflight:
            return
        ch = self.snaps_panel.focused_channel
        value = self._state.get_channel_threshold(ch, self._worker.global_threshold_uv) + delta
        self._set_override(ch, min(-5, max(-500, value)))

    def _set_override(self, channel: int | None, value: float | None = None) -> None:
        if not self._can_override():
            return
        if controls := self._worker.controls:
            controls.submit("override", partial(self._worker.override_threshold, channel, value))
            self._refresh_overrides()
            self._refresh_snaps()
            return
        try:
            self._worker.override_threshold(channel, value)
        except (ValueError, RuntimeError) as exc:
            self.statusBar().showMessage(str(exc), 5000)
        self._refresh_overrides()
        self._refresh_rate_summary()
        self._refresh_snaps()

    def _can_edit_thresholds(self) -> bool:
        controls = self._worker.controls
        return (
            not self._op_inflight
            and not (controls and (controls.is_busy("override") or controls.is_busy("clear")))
        )

    def _can_override(self) -> bool:
        return self._can_edit_thresholds() and self._worker.can_override

    def _refresh_overrides(self) -> None:
        overrides = self._worker.threshold_overrides
        self.overrides_btn.setEnabled(bool(overrides) and self._can_override())
        short = [self._state.get_channel_name(ch) for ch in sorted(overrides)]
        name = short[0] if len(short) == 1 else f"{len(short)} 道"
        self.overrides_btn.setText(f"独立 {name}" + (" · 全部跟随" if overrides else ""))
        lines = [
            f"{self._state.get_channel_name(ch)}  {value:.1f} µV"
            for ch, value in sorted(overrides.items())
        ]
        self.overrides_btn.setToolTip(
            "点击全部恢复跟随，开始新段。独立设置如下\n" + "\n".join(lines)
        )

    def _open_snaps(self, channel: int) -> None:
        if self._op_inflight:
            return
        self.snaps_panel.set_channel(channel)
        self.right_tabs.setCurrentWidget(self.snaps_panel)
        self._refresh_snaps()

    def _join_snaps(self) -> None:
        if self._op_inflight:
            return
        ch = self.snaps_panel.focused_channel
        active = self._worker.active_channels
        if ch not in active:
            self._apply_active_channels([*active, ch][-self._grid_size :])
        self._refresh_snaps()

    def _refresh_snaps(self) -> None:
        if self._op_inflight:
            return
        panel = self.snaps_panel
        ch = panel.focused_channel
        outputs = self._worker.read_only_outputs()
        panel.output_missing = outputs is not None and ch not in outputs
        active = self._worker.active_channels
        old = self._state.get_channel_name(active[0]) if len(active) >= self._grid_size else ""
        panel.join_btn.setToolTip(f"已满，加入后移出 {old}" if old else "加入当前观察组")
        panel.independent = ch in self._worker.threshold_overrides
        panel.can_edit = self._can_override()
        panel.refresh_from_state(
            self._state, self._rates, self._epoch, self.spike_panel.rate_source,
            self._worker.global_threshold_uv,
        )

    def _on_right_tab_changed(self, _index: int) -> None:
        if self.right_tabs.currentWidget() is self.snaps_panel:
            self._refresh_snaps()
        else:
            self._last_heatmap_t = 0

    def _on_artifact_rejection_toggled(self, checked: bool) -> None:
        if self._reject_busy_toggle(self.artifact_reject_check, checked):
            return
        self._worker.set_artifact_rejection(bool(checked))
        self.heatmap_panel.set_filter_hint(
            "已开启同步伪迹抑制（相同或相邻 0.5 ms 箱 · ≥半数且 ≥8 道）"
            if checked else "已关闭同步伪迹抑制"
        )

    def _on_grid_size_changed(self) -> None:
        if self._reject_busy_selection(self.grid_size_combo, self._grid_size):
            return
        new_size = int(self.grid_size_combo.currentData() or 16)
        self._grid_size = new_size
        self.heatmap_panel.set_grid_size(new_size)

        current = self._worker.active_channels
        total = self._state.get_status_snapshot().total_channels
        if len(current) < new_size:
            seen = set(current)
            expanded = list(current)
            outputs = self._worker.read_only_outputs()
            for ch in sorted(outputs) if outputs is not None else range(total):
                if ch not in seen and self._state.channel_enabled(ch):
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
        if self._op_inflight or not selected:
            return
        for ch in selected:
            if not self._state.channel_enabled(ch):
                self.heatmap_panel.set_filter_hint(
                    f"{self._state.get_channel_name(ch)} 在 RHX 中已禁用，请先启用该道",
                    is_warning=True,
                )
                return
        if controls := self._worker.controls:
            controls.submit("channels", partial(self._worker.set_active_channels, selected))
            return
        outputs = self._worker.read_only_outputs()
        missing = set(selected) - outputs if outputs is not None else set()
        if missing:
            self.heatmap_panel.set_filter_hint(
                f"{self._state.get_channel_name(min(missing))} "
                "需要在 RHX 里打开这一路的输出（高通波形）",
                is_warning=True,
            )
            return
        try:
            self._worker.set_active_channels(selected)
        except Exception as exc:
            self._report_error("切换通道失败", str(exc))
            return
        self.spike_panel.set_channels(self._worker.active_channels)
        self.heatmap_panel._active_channels = self._worker.active_channels
        self._last_heatmap_t = 0
        self._sync_controls_state()

    def _ranking_ready(self) -> bool:
        if self._op_inflight:
            return False
        if self._epoch is None or self._display_revision != self._state.display_revision:
            self.heatmap_panel.set_filter_hint("等待本段统计")
            return False
        return True

    def _on_top_n_requested(self, top_n: int) -> None:
        if not self._ranking_ready():
            return
        target_size = 32 if top_n >= 32 else 16
        if self._grid_size != target_size:
            idx = self.grid_size_combo.findData(target_size)
            if idx >= 0:
                self.grid_size_combo.blockSignals(True)
                self.grid_size_combo.setCurrentIndex(idx)
                self.grid_size_combo.blockSignals(False)
            self._grid_size = target_size
            self.heatmap_panel.set_grid_size(target_size)

        outputs = self._worker.read_only_outputs()
        excluded = self._state.excluded_channels()
        top_channels = [
            ch for ch in self._ranking if ch not in excluded and (outputs is None or ch in outputs)
        ][:target_size]
        if not top_channels:
            self.heatmap_panel.set_filter_hint("当前暂无可用通道数据", is_error=True)
            return
        self._apply_active_channels(top_channels)
        self.heatmap_panel.set_filter_hint(
            f"本段已选前 {len(top_channels)} 道："
            f"{top_channels[:6]}{'...' if len(top_channels) > 6 else ''}"
        )

    def _on_sorted_only_requested(self) -> None:
        if not self._ranking_ready():
            return
        sorted_channels = sorted(self._primary_counts.keys() - self._state.excluded_channels())
        if not sorted_channels:
            self.heatmap_panel.set_filter_hint(
                "暂未发现已分选出单元的通道（请先校准分选或选择支持聚类的算法）",
                is_error=True,
            )
            return
        self._apply_active_channels(sorted_channels)
        self.heatmap_panel.set_filter_hint(
            f"已分选 · 显示 {len(self._worker.active_channels)} / 符合 {len(sorted_channels)} 道"
        )

    def _on_reset_channels_requested(self) -> None:
        if self._op_inflight:
            return
        total = self._state.get_status_snapshot().total_channels
        outputs = self._worker.read_only_outputs()
        candidates = sorted(outputs) if outputs is not None else range(total)
        default_channels = [
            ch for ch in candidates if self._state.channel_enabled(ch)
        ][:self._grid_size]
        if not default_channels:
            return
        self._apply_active_channels(default_channels)
        self.heatmap_panel.search_input.clear()
        self.heatmap_panel.set_filter_hint(f"已重置为前 {len(default_channels)} 道可用输出")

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
        self._refresh_open_dialogs()

    def _refresh_open_dialogs(self) -> None:
        for ch_idx in list(self._detail_dialogs):
            dlg = self._detail_dialogs.get(ch_idx)
            if dlg is not None and dlg.isVisible():
                if 0 <= ch_idx < len(self._rates):
                    rate = self._rates[ch_idx]
                    value = format_firing_rate(rate)
                    dlg.display_summary = (
                        f"本段{self.spike_panel.rate_source} {value} | "
                        f"{self._group_counts.get(ch_idx, 0)} 组"
                    )
                dlg.refresh()

    def _sync_controls_state(self) -> None:
        if self._op_inflight:
            self.acquire_btn.setEnabled(False)
            self.acquire_btn.setText(self._op_label)
            return
        connected = self._worker.is_connected
        running = self._worker.is_running
        status = self._state.get_status_snapshot()

        stats = self._worker.rx_stats()
        self._show_rate_cut(stats)
        state = stats.get("connection_state")
        if not state:
            state = "正常" if status.running else "命令已连" if connected else "已断开"
        warning = stats.get("threshold_warning")
        detail = stats.get("stream_error") or warning or self._connection_error
        if "replay_pass" in stats:
            detail = (
                f"第 {stats['replay_pass']} 圈 · {self._worker.playback_seconds():.2f}"
                f" / {stats['duration_s']:.2f} 秒"
            )
        if state == "等首包":
            detail = f"{stats['waveform_port']} 波形"
        if not running and status.last_error:
            detail = status.last_error
        text = f"{state} · {detail}" if detail else state
        if stats.get("stream_error"):
            self.heatmap_panel.set_filter_hint(str(stats["stream_error"]), is_error=True)
        if self._source_name and not connected and not self._stopped_at:
            self._stopped_at = time.strftime("%H:%M:%S")
        tooltip = text
        if warning:
            if detail == warning:
                text = f"{state} · {self._threshold_notice(warning, state)}"
            else:
                tooltip += f"\n{warning}"
        notice = (
            stats.get("stream_error") or stats.get("lag_warning") or stats.get("port_hint")
            or self._connection_error
        )
        self.network_notice.setText(notice or "")
        self.network_notice.setVisible(bool(notice))
        if self._connection_error and len(self._connection_error) > 60:
            text = f"{state} · 连接失败"
        self.connection_label.setText(text)
        self.connection_label.setToolTip(tooltip)
        self.auto_threshold_label.setToolTip(warning or "")
        active = running or self._listen_mode or bool(stats.get("stream_error"))
        self.access_combo.setEnabled(not active and not connected)
        self.network_btn.setVisible(self.source_combo.currentData() == "rhx")
        self.network_btn.setEnabled(not active and not connected)
        self.source_combo.setEnabled(not active)
        self.acquire_btn.setEnabled(True)
        self.acquire_btn.setText("断开" if active else "开始" if self._ready_source else "连接")
        self.calibrate_btn.setEnabled(
            connected
            and running
            and not status.calibrating
            and self._current_requires_calibration()
        )
        self.sorter_combo.setEnabled(not status.calibrating)
        self.mode_combo.setEnabled(not status.calibrating)
        self.max_clusters_spin.setEnabled(not status.calibrating)
        controls = self._worker.controls
        clearing = controls is not None and controls.is_busy("clear")
        if self._showing_preset != self._worker.thresholds_deferred:
            self._sync_threshold_controls()
            self._refresh_overrides()
        editable = self._can_edit_thresholds()
        self.auto_threshold_check.setEnabled(editable and not status.calibrating)
        self.clear_btn.setEnabled(not clearing)
        self.multiplier_combo.setEnabled(editable and self.auto_threshold_check.isChecked())
        self.threshold_spin.setEnabled(editable and not self.auto_threshold_check.isChecked())
        if self.overrides_btn.isEnabled() and not self._can_override():
            self.overrides_btn.setEnabled(False)
        self._show_reception(state)

    def _show_reception(self, state: str) -> None:
        prefix = self._source_name or "等待连接"
        if self._stopped_at:
            prefix = f"上次数据源已停止 {self._stopped_at}  ·  {prefix}"
        elif self._source_name:
            prefix += f"  ·  {state}"
        text = f"{prefix}    {self._receipt}"
        if text != self.source_label.text():
            self.source_label.setText(text)
            self.source_label.setToolTip(text)
            color = ACCENT_WARNING if self._stopped_at else TEXT_MUTED
            self.source_label.setStyleSheet(f"color: {color}; font-weight: 600;")

    def _refresh_rate_summary(self) -> None:
        """Use a single sample cut for coverage, group quality, heatmap and ranking."""
        if self._op_inflight:
            return
        try:
            revision, channels, e = self._state.display_cut()
        except OSError as exc:
            self._state.set_error(f"统计历史不可用：{exc}")
            return
        if e and not e.sealed and e.units and self._worker.is_running:
            # 至多一个任务。换段立即清旧显示，后台读完旧段也不能覆盖新段。
            if self._display_revision != revision:
                self._show_summary(revision, channels, None, {}, {})
            if self._pending_summary is None:
                self._pending_summary = (revision, channels, e, self._grades.submit(_summarize, e))
            return
        summary, counts = _summarize(e) if e else ({}, {})
        self._show_summary(revision, channels, e, summary, counts)

    def _show_summary(
        self, revision: int, channels: list[ChannelConfig], e: EpochSnapshot | None,
        s: dict, primary_counts: dict[int, int],
    ) -> None:
        if revision != self._state.display_revision:
            return
        self._display_revision = revision
        self._epoch = e
        rows = e.channels if e else ()
        computed = [r for r in rows if r.effective_samples]
        current = sum(r.status in ("观察中", "无事件") for r in computed)
        spans = sum(b - a for a, b in e.spans) if e else 0
        gaps = e.end_sample - e.start_sample - spans - e.skipped_samples if e else 0
        received = sum(r.rhx_samples is not None or r.rhx_events > 0 for r in rows)
        self._receipt = (
            f"分段 {e.epoch_id} · 截至样点 {e.end_sample}    波形 {e.waveform_checked} 路"
            f" · 独立事件 {received} 路    缺口 {gaps} 点 · 跳过 {e.skipped_samples} 点"
            if e
            else "等待本段波形"
        )
        if e and any(k.startswith("spike_") and n for k, n in e.losses):
            self._receipt += " · 事件有缺失"
        self.coverage_label.setText(
            f"本段算过 {len(computed)} 路    未算 {len(channels) - len(computed)} 路    "
            f"{'结束时' if e and e.sealed else '在算'} {current} 路"
            if self._source_name or e
            else "连接后显示本段计算范围"
        )
        names = [channels[r.channel_index].native_name for r in computed]
        self.coverage_label.setToolTip(
            "本段有有效样点的通道（含已停算的历史）\n"
            + "\n".join("、".join(names[i:i + 8]) for i in range(0, len(names), 8))
        )
        grades = {code: s.get(f"groups_{code.lower()}", 0) for code in GRADE_NAMES}
        self.groups_btn.setText(
            f"{len(e.units) if e else 0} 组   ·   合格 {grades.get('SUA', 0)}   ▾"
        )
        self.grade_label.setText(
            "    ".join(f"{name} {grades.get(code, 0)}" for code, name in GRADE_NAMES.items())
        )
        rate = s.get("good_rate_hz")
        label = "—" if rate is None else f"{rate:.2f} Hz"
        self.rate_label.setText(
            f"好道平均 {label}   （{s.get('good_candidates', 0)} 峰 ÷ "
            f"{s.get('good_channel_seconds', 0):.2f} 通道秒）    "
            f"检出 {s.get('local_candidates', 0)} 峰 · 未分组 {s.get('unassigned', 0)}"
        )
        panel = self.heatmap_panel
        self._rate_cut = (e.clock_id, e.end_sample) if e else (0, None)
        self._rate_text = (
            f"全部道 {s['all_candidates']} 峰 / {s['all_channel_seconds']:.2f} 通道秒"
            f"   统计截至样点 {e.end_sample}\n"
            f"阻抗异常 {e.impedance_abnormal}/{e.impedance_checked}"
            f"   波形异常 {e.waveform_abnormal}/{e.waveform_checked}   "
            if e
            else "本段统计按有效通道秒计算 · "
        )
        statuses = {
            r.channel_index: "已结束" if e.sealed and r.status == "观察中" else r.status
            for r in rows
        }
        bad = {
            r.channel_index
            for r in rows
            if r.impedance_class in ("open", "short") or r.persistent_waveform_fault
        }
        self._primary_counts = primary_counts
        self._group_counts = (
            {ch: len(units) for ch, units in e.units_by_channel.items()} if e else {}
        )
        # 有独立事件覆盖时全榜按事件口，无覆盖则整榜按本地。不给缺测填零。
        by_source = any(r.rhx_rate_hz is not None for r in rows)
        rates = np.full(len(channels), np.nan)
        for row in rows:
            value = row.rhx_rate_hz if by_source else row.local_rate_hz
            if value is not None:
                rates[row.channel_index] = value
        self._rates = rates
        excluded = bad | {c.channel_index for c in channels if not c.enabled} | {
            r.channel_index for r in rows
            if r.status in ("已屏蔽", "已停止计算") and not r.rhx_samples
        }
        self._ranking = [
            ch
            for ch in select_top_active_channels(rates, len(rates))
            if ch not in excluded and np.isfinite(rates[ch])
        ]
        if self.right_tabs.currentWidget() is self.row_view_page:
            panel.update_heatmap(
                rates,
                self._state.get_active_channels(),
                self._group_counts,
                excluded,
                statuses,
                bad,
                self._ranking,
                "事件" if by_source else "本地",
            )
        self.spike_panel.epoch = e
        self.spike_panel.rate_source = "事件" if by_source else "本地"

        self._show_rate_cut(self._worker.rx_stats())

    def _show_rate_cut(self, stats: dict) -> None:
        if not self._rate_text:
            return
        status = self._state.get_status_snapshot()
        clock, sample = self._rate_cut
        if sample is None or status.as_of_sample is None:
            self.heatmap_panel.rate_summary.setText(f"{self._rate_text}等待本段首包")
            return
        received = stats.get("received_sample")
        if received is None:
            # 文件偏移和设备时间戳不一定同起点，中途还可能有缺口。
            received = status.as_of_sample
        if clock != stats.get("received_clock_id", status.clock_id) or received < sample:
            gap = "时钟已换，等待更新"
        else:
            ms = (received - sample) * 1000 / self._state.sample_rate_hz
            gap = f"距已收数据 {ms:.1f} ms"
        self.heatmap_panel.rate_summary.setText(f"{self._rate_text}{gap}")

    def _on_ui_tick(self) -> None:
        if self._op_inflight:
            return
        self._receive_controls()
        if self._pending_summary and self._pending_summary[-1].done():
            revision, channels, epoch, task = self._pending_summary
            self._pending_summary = None
            if revision == self._state.display_revision:
                self._show_summary(revision, channels, epoch, *task.result())
            else:
                self._last_heatmap_t = 0
        now = time.perf_counter()
        if self._last_tick_t is not None:
            dt = now - self._last_tick_t
            if dt > 1e-4:
                inst_fps = 1.0 / dt
                self._fps_ema = (
                    inst_fps if self._fps_ema <= 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)
                )
        self._last_tick_t = now

        active = self._state.get_active_channels()
        if self.spike_panel.active_channels != sorted(active):
            self.spike_panel.set_channels(active)
            if self._worker.controls is not None and not self._op_inflight:
                self._refresh_auto_threshold_label()

        if self._display_revision != self._state.display_revision or (
            not self.spike_panel.dragging and now - self._last_heatmap_t >= 0.8
        ):
            self._refresh_rate_summary()
            self._last_heatmap_t = now
        if self.right_tabs.currentWidget() is self.snaps_panel:
            self._refresh_snaps()
        else:
            self.spike_panel.refresh_from_state(self._state, self._rates, paced=True)
        self._refresh_open_dialogs()

        status = self._state.get_status_snapshot()
        if self._last_calibrating and not status.calibrating:
            # 校准（自动或手动）刚结束：把提示从“收集中”更新为最终结果
            self.heatmap_panel.set_filter_hint(status.calib_message)
            self._refresh_auto_threshold_label()
            if "校准完成" in status.calib_message:
                self._calibration_done = True
        self._last_calibrating = status.calibrating
        self.fps_label.setText(f"UI 刷新: {self._fps_ema:.1f} FPS")
        self.latency_label.setText(f"批计算耗时: {status.avg_batch_latency_ms:.2f} ms")
        losses = f"丢帧数: {status.dropped_count} 块"
        if status.pending_event_count:
            losses += f" · 待确认 {status.pending_event_count} 条事件"
        self.dropped_label.setText(losses)
        self.artifact_label.setText(
            f"伪迹抑制 {status.suppressed_intervals} 次 · {status.suppressed_artifact_count} 峰"
            f" · {status.suppressed_seconds * 1000:.2f} ms"
        )
        band = self._worker.detection_band()
        provider = band.get("provider")
        if provider == "RHX":
            cutoff = band.get("highpass_hz")
            setting = f"{cutoff:g} Hz" if cutoff is not None else "截止频率未知"
            label = f"RHX 高通 {setting}"
        elif provider in ("local", "generator"):
            origin = "本软件" if provider == "local" else "仿真噪声"
            limits = band.get("band_hz")
            setting = f"{limits[0]}–{limits[1]} Hz" if limits else "未带通"
            label = f"{origin} {setting}"
        else:
            label = "未知" if self._source_name else "待连接"
        self.band_label.setText(f"检测频带 {label}")
        warmup = "预热 待开始" if status.as_of_sample is None else "预热已结束"
        if status.warmup_remaining:
            seconds = status.warmup_remaining / self._state.sample_rate_hz
            warmup = ("停在预热期" if self._state.display_finished
                      else f"预热剩余 {seconds:.2f} s")
        self.warmup_label.setText(warmup)
        self.active_ch_label.setText(
            f"行视图: {status.active_channel_count} / {status.total_channels}"
        )

        requires_calibration = self._current_requires_calibration()
        if status.calibrating:
            self._calibration_done = False
            self.calibrate_btn.setText(f"校准中 {status.calib_progress}%")
        elif self._calibration_done and status.is_calibrated:
            self.calibrate_btn.setText("校准完成")
        else:
            self._calibration_done = False
            self.calibrate_btn.setText("校准分选")
        if (
            not self._op_inflight
            and self.auto_threshold_check.isChecked()
            and self._worker.auto_threshold_values
        ):
            self._refresh_auto_threshold_label()
        if not requires_calibration:
            fits = self._worker.fit_progress()
            label = "在线学习（无需校准）"
            if fits is not None:
                label = (f"初拟合 {fits.initial_done}/{fits.initial_total} · "
                         f"重拟合 {fits.refit_done}/{fits.refit_total}")
                if fits.failed:
                    label += f" · 失败 {fits.failed}"
            self.calib_status_label.setText(label)
            self.calib_status_label.setToolTip("在线学习无需校准。已完成 / 已请求，含排队任务。")
        else:
            self.calib_status_label.setText(f"校准状态: {status.calib_message}")
        if status.calibrating:
            self.calib_status_label.setStyleSheet(f"color: {ACCENT_WARNING};")
        elif status.is_calibrated:
            self.calib_status_label.setStyleSheet(f"color: {ACCENT_SUCCESS};")
        elif status.last_error:
            self.calib_status_label.setStyleSheet(f"color: {ACCENT_DANGER};")
        else:
            self.calib_status_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.dropped_label.setStyleSheet(
            f"color: {ACCENT_WARNING};" if status.dropped_count > 0 else f"color: {ACCENT_PRIMARY};"
        )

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
        wave_port, spike_port = stats.get("waveform_port", 5001), stats.get("spike_port", 5002)
        if wf_bytes > 0:
            age = float(stats.get("waveform_age_s", -1.0))
            if not stats.get("waveform_reader_alive", False):
                problems.append(f"{wave_port} 波形 reader 已停止")
            elif age > 2.0:
                problems.append(f"{wave_port} 波形 {age:.1f}s 无数据")
        if sp_bytes > 0:
            age = float(stats.get("spike_age_s", -1.0))
            if not stats.get("spike_reader_alive", False):
                problems.append(f"{spike_port} Spike reader 已停止")
            elif problems and age > 2.0:
                # 事件是稀疏的，仅作为波形故障的背景，不独立触发告警。
                problems.append(f"{spike_port} 已 {age:.1f}s 无事件，连接仍开")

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

    def _finish_close(self, message: str) -> None:
        if message:
            QMessageBox.warning(self, "请核对 RHX 设置", message)
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Keep the window responsive until writable RHX settings are restored."""
        self._closing.set()
        self._listen_timer.stop()
        self._listen_mode = False
        if self._worker.controls is not None or (
            self._op_inflight and self.access_combo.currentIndex() == 1
        ):
            event.ignore()
            if not self._op_inflight:
                self._start_disconnect_task()
            else:
                self.connection_label.setText("正在恢复 RHX 设置…")
            return
        self._grades.shutdown(wait=True, cancel_futures=True)
        self._ui_timer.stop()
        self._op_generation += 1
        self._op_inflight = False
        if self._op_thread is not None:
            self._op_thread.join()
        self._stop_rx_monitor()
        for dlg in list(self._detail_dialogs.values()):
            dlg.close()
        self._detail_dialogs.clear()
        self._worker.disconnect()
        if self._export_thread is not None:
            self._export_thread.join()
        super().closeEvent(event)


def launch_gui(
    default_source: str = "rhx",
    default_sorter: str = "online_gmm",
    default_grid_size: int = 16,
    auto_connect: bool = False,
    auto_start: bool = False,
    max_clusters: int = 4,
    smoke_test: bool = False,
    rhx_endpoint: dict | None = None,
) -> int:
    """配置 pyqtgraph 与 PySide6 应用并启动主监控窗口。"""
    # 更细的 GIL 切换粒度，降低接收线程被长任务饿死的概率。
    sys.setswitchinterval(0.001)
    pg.setConfigOptions(
        antialias=False,
        useOpenGL=False,
        background="#000000",
        foreground="#D0D0D0",
    )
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
        rhx_endpoint=rhx_endpoint,
        max_clusters=max_clusters,
    )
    # 防止在外部已创建 QApplication 的场景下局部引用被提前垃圾回收
    app._intan_main_window = window  # type: ignore[attr-defined]
    window.show()
    if smoke_test:
        QTimer.singleShot(500, window.close)
    if owns_app and smoke_test:
        result = int(app.exec())
        if result == 0 and not window.isVisible():
            print("GUI smoke test passed")
            return 0
        return result or 1
    if owns_app:
        return int(app.exec())
    return 0

