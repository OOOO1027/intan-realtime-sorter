"""TDT Synapse 风格单通道 Snaps：连续波形 + 叠加波形 + 3D 特征簇（2 维展示）+ 单元小窗。"""

from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import periodogram

from ..core.statistics import EpochSnapshot
from .state import UIStateStore, build_nan_joined_curves, format_firing_rate
from .theme import (
    BG_PLOT,
    BORDER_COLOR,
    GRADE_NAMES,
    PLOT_BORDER,
    PLOT_FG,
    PLOT_MUTED,
    combo_style_rules,
    get_unit_color_rgba,
    unit_glyph,
    unit_symbol,
)

MAX_SNAP_WAVEFORMS = 80


class TDTSnapsWorkbench(QFrame):
    """仿 TDT Synapse 的单通道四联动查看器：只读展示，不参与通道选择与采集联动。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")

        self._channel_index = 0
        self._threshold_uv = -50.0
        self._y_scale: str | float = "auto"
        self._auto_y_bounds: tuple[float, float] | None = None
        self._show_unsorted = False
        self._combo_count: int = 0
        self._empty_hint: str = ""

        self._last_trace_version = -1
        self._last_channel_version = -1
        self._last_rate_text = ""
        self._auto_y_updates = 0
        self._last_auto_y_t = 0.0
        self._x_cache_len = 0
        self._x_cache_sr = 0.0
        self._x_axis = np.empty(0, dtype=np.float32)
        self._curve_nonempty: dict[str, bool] = {}

        self.output_missing = False
        self.can_edit = False
        self.disabled = False
        self.independent = False
        self._selected: int | None = None
        self._titles: dict[int, str] = {}
        self._last_spectrum_t = 0.0
        self._last_epoch: EpochSnapshot | None = None
        self._setup_ui()

    @property
    def focused_channel(self) -> int:
        return self._channel_index

    def _setup_ui(self) -> None:
        # 整个标签页内容区统一为纯黑底 + 浅色文字（控件仍保持白底黑字）
        self.setStyleSheet(
            f"""
            QFrame#PanelCard {{ background-color: {BG_PLOT}; border: none; border-radius: 0px; }}
            QWidget {{ background-color: {BG_PLOT}; color: {PLOT_FG}; }}
            QLabel {{ background: transparent; color: {PLOT_FG}; }}
            {combo_style_rules()}
            QScrollArea {{ background-color: {BG_PLOT}; }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        # 标题栏：下拉框只决定“本面板显示哪一路”，不改变左侧通道选择
        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("单道查看")
        title.setToolTip("TDT Snaps 单道查看器。切换这里的通道不更改采集范围。")
        title.setStyleSheet("font-size: 13px; font-weight: 600;")
        header.addWidget(title)

        self.channel_combo = QComboBox()
        self.channel_combo.setEditable(False)
        self.channel_combo.setMaxVisibleItems(18)
        self.channel_combo.setMinimumWidth(145)
        self.channel_combo.setMaximumWidth(280)
        self.channel_combo.setToolTip(
            "选择本面板要看的通道（仅影响这个面板，不改变左侧激活通道、也不影响采集）"
        )
        self.channel_combo.activated.connect(self._on_channel_combo_activated)
        header.addWidget(self.channel_combo)

        self._info_label = QLabel("当前通道：Ch 0 | 发放率 0.0 Hz | 已分选 0 单元")
        self._info_label.setStyleSheet("color: #64B5F6; font-size: 12px;")
        header.addWidget(self._info_label)
        self.join_btn = QPushButton("加入观察")
        self.join_btn.hide()
        header.addWidget(self.join_btn)
        header.addStretch(1)
        self.threshold_label = QLabel()
        header.addWidget(self.threshold_label)
        self.minus_btn = QPushButton("−5")
        self.plus_btn = QPushButton("+5")
        self.follow_btn = QPushButton("恢复跟随")
        for btn in (self.minus_btn, self.plus_btn, self.follow_btn):
            btn.setToolTip("调整本道检出阈值（µV，微伏）或恢复全局默认。更改会开始新段。")
            header.addWidget(btn)

        root.addLayout(header)
        self.identity_label = QLabel()
        self.identity_label.setTextFormat(Qt.TextFormat.PlainText)
        self.identity_label.setWordWrap(True)
        self.identity_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.identity_label)

        self._body = QWidget()
        body_layout = QVBoxLayout(self._body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(5)

        axis_font = QFont()
        axis_font.setPointSize(8)

        # 1. 上方：聚焦通道实时连续高通波形条
        self.trace_plot = pg.PlotWidget()
        self.trace_plot.setBackground(BG_PLOT)
        self.trace_plot.setFixedHeight(78)
        self.trace_plot.setToolTip("本道连续高通电压（微伏），虚线为本道检出阈值。")
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.hideButtons()
        self.trace_plot.setMenuEnabled(False)
        self.trace_plot.hideAxis("bottom")
        t_left = self.trace_plot.getAxis("left")
        t_left.setWidth(46)
        t_left.setTickFont(axis_font)
        t_left.setPen(pg.mkPen(PLOT_FG))
        self.trace_plot.setYRange(-120.0, 120.0, padding=0.05)

        self.trace_curve = self.trace_plot.plot(pen=pg.mkPen("#E5E5E5", width=1.0))
        self.trace_thr_line = pg.InfiniteLine(
            pos=self._threshold_uv,
            angle=0,
            pen=pg.mkPen("#F59E0B", width=1.0, style=Qt.PenStyle.DashLine),
        )
        self.trace_plot.addItem(self.trace_thr_line)
        body_layout.addWidget(self.trace_plot)

        # 2. 下方三栏：左侧放大叠加 | 中左 3D 特征簇（2 维展示） | 右侧 U0 + Unit 1..4 独立 Snaps
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(6)

        # 2A. 放大叠加图
        self.zoom_plot = pg.PlotWidget()
        self.zoom_plot.setBackground(BG_PLOT)
        self.zoom_plot.setMinimumHeight(175)
        self.zoom_plot.setTitle("叠加波形 · 白线为所选均值", color=PLOT_MUTED, size="9pt")
        self.zoom_plot.setMouseEnabled(x=False, y=False)
        self.zoom_plot.hideButtons()
        self.zoom_plot.setMenuEnabled(False)
        z_left = self.zoom_plot.getAxis("left")
        z_bot = self.zoom_plot.getAxis("bottom")
        z_left.setWidth(46)
        z_left.setTickFont(axis_font)
        z_bot.setTickFont(axis_font)
        z_left.setPen(pg.mkPen(PLOT_FG))
        z_bot.setPen(pg.mkPen(PLOT_FG))

        self.zoom_unsorted_curve = self.zoom_plot.plot(
            pen=pg.mkPen(get_unit_color_rgba(0, 95), width=0.9),
            connect="finite",
        )
        self.zoom_unit_curves: dict[int, pg.PlotDataItem] = {}
        self.zoom_tpl_curves: dict[int, pg.PlotDataItem] = {}
        self.zoom_thr_line = pg.InfiniteLine(
            pos=self._threshold_uv,
            angle=0,
            pen=pg.mkPen("#E2E8F0", width=1.0, style=Qt.PenStyle.DashLine),
        )
        self.zoom_plot.addItem(self.zoom_thr_line)
        self.zoom_empty_text = pg.TextItem(text="暂无波形", color=PLOT_MUTED, anchor=(0.0, 0.5))
        self.zoom_plot.addItem(self.zoom_empty_text)
        self.zoom_empty_text.setPos(0.02, 0.0)
        bottom_row.addWidget(self.zoom_plot, stretch=24)

        # 2B. 3D PCA 特征空间散点图（取前两维展示）
        self.pca_plot = pg.PlotWidget()
        self.pca_plot.setBackground(BG_PLOT)
        self.pca_plot.setStyleSheet(
            f"QGraphicsView {{ border: 1px solid {PLOT_BORDER}; border-radius: 2px; }}"
        )
        self.pca_plot.setMinimumHeight(175)
        self.pca_plot.setTitle("波形特征 · 前两维", color=PLOT_MUTED, size="9pt")
        self.pca_plot.setMouseEnabled(x=False, y=False)
        self.pca_plot.hideButtons()
        self.pca_plot.setMenuEnabled(False)
        self.pca_plot.hideAxis("left")
        self.pca_plot.hideAxis("bottom")
        self.pca_plot.showGrid(x=True, y=True, alpha=0.18)

        self.pca_scatters: dict[int, pg.ScatterPlotItem] = {}

        self.pca_centers = pg.ScatterPlotItem(size=12, symbol="+", pxMode=True)
        self.pca_centers.setZValue(15)
        self.pca_plot.addItem(self.pca_centers)

        self.pca_empty_text = pg.TextItem(
            text="暂无特征点",
            color=PLOT_MUTED,
            anchor=(0.5, 0.5),
        )
        self.pca_plot.addItem(self.pca_empty_text)
        self.pca_empty_text.setPos(0.0, 0.0)
        bottom_row.addWidget(self.pca_plot, stretch=22)

        # 2C. 右侧：U0 + 动态 Unit 分格 Snaps 视图（横向滚动）
        self.snap_scroll = QScrollArea()
        self.snap_scroll.setWidgetResizable(True)
        self.snap_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.snap_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.snap_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.snap_scroll.setStyleSheet(
            f"QScrollArea {{ background-color: {BG_PLOT}; border: 1px solid {BORDER_COLOR};"
            " border-radius: 4px; }"
        )
        self.snap_container = QWidget()
        self.snap_container.setObjectName("SnapContainer")
        self.snap_container.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.snap_container.setStyleSheet(f"#SnapContainer {{ background-color: {BG_PLOT}; }}")
        self._snap_layout = QGridLayout(self.snap_container)
        self._snap_layout.setContentsMargins(4, 4, 4, 4)
        self._snap_layout.setSpacing(4)
        self.snap_scroll.setWidget(self.snap_container)

        self.snap_plots: dict[int, pg.PlotWidget] = {}
        self.snap_wave_curves: dict[int, pg.PlotDataItem] = {}
        self.snap_tpl_curves: dict[int, pg.PlotDataItem] = {}
        self.snap_headers: dict[int, QPushButton] = {}
        self.snap_boxes: dict[int, QFrame] = {}
        self.snap_thr_lines: dict[int, pg.InfiniteLine] = {}
        self._unit_set: frozenset[int] = frozenset()
        self._unit_slots: dict[int, dict] = {}
        self._free_unit_slots: list[dict] = []

        # 没有任何单元/波形时的占位提示（U0 不再常驻）
        self._snap_empty_label = QLabel("暂无数据")
        self._snap_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._snap_empty_label.setWordWrap(True)
        self._snap_empty_label.setStyleSheet(
            f"color: {PLOT_MUTED}; font-size: 11px; border: none; background: transparent;"
        )
        self._snap_layout.addWidget(self._snap_empty_label, 0, 0, 1, 2)

        bottom_row.addWidget(self.snap_scroll, stretch=54)
        body_layout.addLayout(bottom_row, stretch=3)
        spectra = QHBoxLayout()
        self.voltage_plot = pg.PlotWidget()
        self.event_plot = pg.PlotWidget()
        for plot in (self.voltage_plot, self.event_plot):
            plot.setBackground(BG_PLOT)
            plot.setMouseEnabled(x=False, y=False)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            style = {"color": PLOT_MUTED, "font-size": "10px"}
            plot.setLabel("bottom", "频率 (Hz)", **style)
            plot.setLabel("left", "功率谱密度 (dB)", **style)
            plot.getAxis("left").setWidth(60)
            plot.getAxis("left").setTickFont(axis_font)
            plot.getAxis("bottom").setTickFont(axis_font)
            plot.showGrid(y=True, alpha=0.2)
            plot.setMinimumHeight(124)
            plot.setMaximumHeight(220)
            plot.setToolTip(
                "按最近连续有效电压与本道本地峰计算，最多 1 秒。横轴 Hz（赫兹）。"
                "纵轴为每赫兹功率的分贝值，参考量分别是 1 µV²/Hz 和 1 (次/秒)²/Hz。"
            )
            spectra.addWidget(plot)
        self.harmonic_marks = [
            self.voltage_plot.addLine(x=f, pen=pg.mkPen("#A8793D", style=Qt.DashLine))
            for f in range(50, 3000, 100)
        ]
        self.voltage_curve = self.voltage_plot.plot(pen=pg.mkPen("#80D9FF", width=1.2))
        self.event_curve = self.event_plot.plot(pen=pg.mkPen("#FFCE67", width=1.2))
        self.voltage_plot.setXRange(0, 3000, padding=0)
        self.event_plot.setXRange(0, 200, padding=0)
        body_layout.addLayout(spectra, stretch=2)
        root.addWidget(self._body, stretch=1)

        self._apply_y_range(-100.0, 80.0)

    def _create_unit_slot(self, uid: int) -> dict:
        """创建一套单元展示控件（放大曲线、PCA 散点、Snaps 小窗），供槽位复用。"""
        box = QFrame()
        box.setStyleSheet(f"border: 1px solid #555555; background-color: {BG_PLOT};")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(2, 2, 2, 2)
        box_layout.setSpacing(1)

        header = QPushButton(f"U{uid}")
        header.setProperty("unit_id", uid)
        header.setToolTip("点击突出显示该组的均值。U 后的数字是组号，U0 表示未分组。")
        header.clicked.connect(lambda: self._select_unit(header.property("unit_id")))
        header.setFixedHeight(38)
        box_layout.addWidget(header)

        plot = pg.PlotWidget()
        plot.setBackground(BG_PLOT)
        plot.setMinimumSize(50, 42)
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.setXRange(0.0, 2.0, padding=0.02)
        w_alpha = 115 if uid == 0 else 185
        wave_curve = plot.plot(
            pen=pg.mkPen(get_unit_color_rgba(uid, w_alpha), width=1.0),
            connect="finite",
        )
        wave_curve.setZValue(2)
        tpl_curve = plot.plot(pen=pg.mkPen("#FFFFFF", width=1.8))
        tpl_curve.setZValue(10)
        thr_line = pg.InfiniteLine(
            pos=self._threshold_uv,
            angle=0,
            pen=pg.mkPen("#94A3B8", width=0.9, style=Qt.PenStyle.DashLine),
        )
        plot.addItem(thr_line)
        box_layout.addWidget(plot, stretch=1)

        zoom_curve = self.zoom_plot.plot(
            pen=pg.mkPen(get_unit_color_rgba(uid, 150), width=1.0),
            connect="finite",
        )
        zoom_curve.setZValue(2 + uid)
        zoom_tpl_curve = self.zoom_plot.plot(pen=pg.mkPen("#FFFFFF", width=2.0))
        zoom_tpl_curve.setZValue(10 + uid)

        alpha = 110 if uid == 0 else 220
        scatter = pg.ScatterPlotItem(
            size=5 if uid == 0 else 6,
            symbol=unit_symbol(uid),
            pxMode=True,
            brush=pg.mkBrush(*get_unit_color_rgba(uid, alpha)),
            pen=pg.mkPen(None),
        )
        scatter.setZValue(1 if uid == 0 else (2 + uid))
        self.pca_plot.addItem(scatter)

        return {
            "uid": int(uid),
            "box": box,
            "plot": plot,
            "header": header,
            "wave_curve": wave_curve,
            "tpl_curve": tpl_curve,
            "thr_line": thr_line,
            "zoom_curve": zoom_curve,
            "zoom_tpl_curve": zoom_tpl_curve,
            "scatter": scatter,
        }

    def _bind_unit_slot(self, slot: dict, uid: int) -> None:
        """把回收的槽位换绑到新 unit：更新标题/颜色并清掉旧数据。"""
        slot["uid"] = int(uid)
        slot["header"].setProperty("unit_id", uid)
        slot["header"].setFixedHeight(38)
        slot["header"].setStyleSheet("")
        w_alpha = 115 if uid == 0 else 185
        slot["wave_curve"].setPen(pg.mkPen(get_unit_color_rgba(uid, w_alpha), width=1.0))
        slot["zoom_curve"].setPen(pg.mkPen(get_unit_color_rgba(uid, 150), width=1.0))
        slot["zoom_curve"].setZValue(2 + uid)
        slot["zoom_tpl_curve"].setZValue(10 + uid)
        alpha = 110 if uid == 0 else 220
        scatter = slot["scatter"]
        scatter.setBrush(pg.mkBrush(*get_unit_color_rgba(uid, alpha)))
        scatter.setSymbol(unit_symbol(uid))
        scatter.setSize(5 if uid == 0 else 6)
        scatter.setZValue(1 if uid == 0 else (2 + uid))
        for key in ("wave_curve", "tpl_curve", "zoom_curve", "zoom_tpl_curve", "scatter"):
            slot[key].setData([], [])
        slot["thr_line"].setValue(self._threshold_uv)
        for prefix in ("zoom_u", "zoom_t", "snap_u", "snap_t"):
            self._curve_nonempty[f"{prefix}{uid}"] = False

    def _attach_unit_slot(self, slot: dict, uid: int) -> None:
        self.snap_boxes[uid] = slot["box"]
        self.snap_plots[uid] = slot["plot"]
        self.snap_wave_curves[uid] = slot["wave_curve"]
        self.snap_tpl_curves[uid] = slot["tpl_curve"]
        self.snap_headers[uid] = slot["header"]
        self.snap_thr_lines[uid] = slot["thr_line"]
        self.zoom_unit_curves[uid] = slot["zoom_curve"]
        self.zoom_tpl_curves[uid] = slot["zoom_tpl_curve"]
        self.pca_scatters[uid] = slot["scatter"]

    def _detach_unit_slot(self, uid: int) -> dict | None:
        slot = self._unit_slots.pop(uid, None)
        self.zoom_unit_curves.pop(uid, None)
        self.zoom_tpl_curves.pop(uid, None)
        self.pca_scatters.pop(uid, None)
        box = self.snap_boxes.pop(uid, None)
        self.snap_plots.pop(uid, None)
        self.snap_wave_curves.pop(uid, None)
        self.snap_tpl_curves.pop(uid, None)
        self.snap_headers.pop(uid, None)
        self.snap_thr_lines.pop(uid, None)
        if box is not None:
            self._snap_layout.removeWidget(box)
            box.hide()
        if slot is not None:
            for key in ("zoom_curve", "zoom_tpl_curve", "scatter"):
                slot[key].setData([], [])
        return slot

    def _reflow_snap_units(self) -> None:
        ordered = sorted(self.snap_plots)
        for index, uid in enumerate(ordered):
            self._snap_layout.addWidget(self.snap_boxes[uid], index % 2, index // 2)
        if not ordered:
            self._snap_layout.addWidget(self._snap_empty_label, 0, 0, 1, 2)
        columns = max(1, (len(ordered) + 1) // 2)
        self.snap_container.setMinimumWidth(columns * 184)
        self._snap_layout.setRowStretch(0, 1)
        self._snap_layout.setRowStretch(1, int(len(ordered) > 1))

    def _ensure_units(self, wanted: set[int]) -> None:
        """只保留真实存在的单元窗（U0 也只在有未分选片段时才出现）。

        在线重聚类会让 unit 编号频繁变化。单元窗、放大曲线和特征散点的控件按槽位
        复用：换绑到新 unit 而不是销毁后重建 pg.PlotWidget（与逐通道行视图同样的修复）。
        """
        wanted_set = {int(uid) for uid in wanted if int(uid) >= 0}
        if wanted_set == self._unit_set and (not wanted_set or self._selected in wanted_set):
            return
        self._unit_set = frozenset(wanted_set)
        for uid in [uid for uid in self._unit_slots if uid not in wanted_set]:
            slot = self._detach_unit_slot(uid)
            if slot is not None:
                self._free_unit_slots.append(slot)
        for uid in sorted(wanted_set):
            if uid in self._unit_slots:
                continue
            if self._free_unit_slots:
                slot = self._free_unit_slots.pop()
                self._bind_unit_slot(slot, uid)
            else:
                slot = self._create_unit_slot(uid)
            self._unit_slots[uid] = slot
            self._attach_unit_slot(slot, uid)
        self._snap_empty_label.setVisible(not wanted_set)
        if self._selected not in wanted_set:
            self._selected = min((u for u in wanted_set if u > 0), default=None)
        self._reflow_snap_units()
        # 新建的盒子在 addWidget/reparent 之前不能 show()：无父控件的 QFrame.show()
        # 会弹出一个独立的顶层窗口。必须先放进网格布局（reparent）再显示。
        for slot in self._unit_slots.values():
            slot["box"].show()

    def _clear_dynamic_units(self) -> None:
        self._unit_set = frozenset()
        for uid in list(self._unit_slots):
            slot = self._detach_unit_slot(uid)
            if slot is not None:
                self._free_unit_slots.append(slot)
        # 槽位只是从网格布局里摘下来、控件仍挂在 zoom_plot / pca_plot 上。
        # 清除数据时要把曲线和散点的数据也清空，否则旧的叠加波形和特征簇
        # 还会画在图里（复用槽位后不能靠删除控件来清画面）。
        for slot in self._free_unit_slots:
            for key in ("wave_curve", "tpl_curve", "zoom_curve", "zoom_tpl_curve", "scatter"):
                slot[key].setData([], [])
        self._set_curve_data("zoom_unsorted", self.zoom_unsorted_curve, [], [])
        self.pca_centers.setData([])
        self.zoom_empty_text.setVisible(True)
        self.pca_empty_text.setVisible(True)
        self._snap_empty_label.setVisible(True)
        self._reflow_snap_units()
        self._last_channel_version = -1
        self.snap_scroll.horizontalScrollBar().setValue(0)

    def reset_data(self) -> None:
        """清空 TDT 的 trace/特征/单元小窗，回到空状态提示。"""
        self._last_trace_version = -1
        self._last_channel_version = -1
        self._last_rate_text = ""
        self._last_epoch = None
        self._last_spectrum_t = 0
        self._combo_count = 0
        self._selected = None
        self.voltage_curve.setData([], [])
        self.event_curve.setData([], [])
        self.pca_centers.setData([])
        self.zoom_unsorted_curve.setData([], [])
        self.trace_curve.setData([], [])
        self._clear_dynamic_units()
        self.zoom_empty_text.setVisible(True)
        self.pca_empty_text.setVisible(True)

    # ------------------------------------------------------------------
    # 聚焦通道下拉框
    # ------------------------------------------------------------------
    def _sync_channel_items(self, state: UIStateStore) -> None:
        """下拉项 = 全部采集通道，由本面板独立管理，与左侧激活通道无关。"""
        total = int(state.get_status_snapshot().total_channels)
        if total == self._combo_count:
            return
        self._combo_count = total
        channels = state.channels
        self.channel_combo.blockSignals(True)
        try:
            self.channel_combo.clear()
            for config in channels:
                self.channel_combo.addItem(
                    f"Ch {config.channel_index:03d} · {config.native_name}",
                    config.channel_index,
                )
        finally:
            self.channel_combo.blockSignals(False)
        self._sync_combo_to(self._channel_index)

    def _sync_combo_to(self, channel_index: int) -> None:
        """把下拉框显示对齐到本面板当前通道（不触发选中回调）。"""
        index = self.channel_combo.findData(int(channel_index))
        self.channel_combo.blockSignals(True)
        try:
            self.channel_combo.setCurrentIndex(index)
        finally:
            self.channel_combo.blockSignals(False)

    def _on_channel_combo_activated(self, index: int) -> None:
        data = self.channel_combo.itemData(index)
        if data is not None:
            self.set_channel(int(data))

    def set_channel(self, channel_index: int) -> None:
        ch = int(channel_index)
        if ch != self._channel_index:
            self._channel_index = ch
            self._selected = None
            self._last_spectrum_t = 0
            self._auto_y_bounds = None
            self._auto_y_updates = 0
            self._last_auto_y_t = 0.0
            self._last_trace_version = -1
            self._last_channel_version = -1
        self._sync_combo_to(ch)

    def set_threshold_uv(self, threshold_uv: float) -> None:
        self._threshold_uv = float(threshold_uv)
        self.trace_thr_line.setValue(self._threshold_uv)
        self.zoom_thr_line.setValue(self._threshold_uv)
        for line in self.snap_thr_lines.values():
            line.setValue(self._threshold_uv)

    def set_y_scale(self, y_scale: str | float) -> None:
        self._y_scale = y_scale
        self._auto_y_bounds = None
        self._auto_y_updates = 0
        self._last_auto_y_t = 0.0
        if y_scale == "classic":
            self._apply_y_range(-260.0, 140.0)
        elif isinstance(y_scale, (int, float)):
            bound = max(20.0, abs(float(y_scale)))
            self._apply_y_range(-bound, bound)
        else:
            neg_b = max(80.0, abs(self._threshold_uv) * 1.4)
            self._apply_y_range(-neg_b, 65.0)
        self._last_channel_version = -1

    def set_show_unsorted(self, show: bool) -> None:
        self._show_unsorted = bool(show)
        self._last_channel_version = -1

    def _apply_y_range(self, y_min: float, y_max: float) -> None:
        self.zoom_plot.setYRange(y_min, y_max, padding=0.05)
        for p in self.snap_plots.values():
            p.setYRange(y_min, y_max, padding=0.05)
        trace_bound = max(abs(y_min), abs(y_max), 80.0)
        self.trace_plot.setYRange(-trace_bound, trace_bound, padding=0.05)

    def _set_curve_data(
        self,
        key: str,
        curve: pg.PlotDataItem,
        x: np.ndarray | list,
        y: np.ndarray | list,
        **kw,
    ) -> None:
        is_empty = len(x) == 0
        if is_empty:
            if self._curve_nonempty.get(key, False):
                curve.setData([], [])
                self._curve_nonempty[key] = False
            return
        curve.setData(x, y, **kw)
        self._curve_nonempty[key] = True

    def _update_auto_y_range(self, waveforms: list[np.ndarray]) -> None:
        if self._y_scale != "auto" or not waveforms:
            return
        now = time.monotonic()
        if self._auto_y_updates >= 3 and (now - self._last_auto_y_t) < 0.5:
            return
        self._auto_y_updates += 1
        self._last_auto_y_t = now
        mat = np.vstack(waveforms)
        neg_p = max(60.0, float(-np.percentile(mat, 2)) * 1.25, abs(self._threshold_uv) * 1.35)
        pos_p = max(45.0, float(np.percentile(mat, 98)) * 1.35)
        if self._auto_y_bounds is None:
            self._auto_y_bounds = (neg_p, pos_p)
            self._apply_y_range(-neg_p, pos_p)
            return
        cur_neg, cur_pos = self._auto_y_bounds
        if (
            abs(neg_p - cur_neg) / max(cur_neg, 1.0) > 0.15
            or abs(pos_p - cur_pos) / max(cur_pos, 1.0) > 0.15
        ):
            self._auto_y_bounds = (neg_p, pos_p)
            self._apply_y_range(-neg_p, pos_p)

    def _get_x_axis(self, n_samples: int, sample_rate_hz: float) -> np.ndarray:
        if (
            n_samples != self._x_cache_len
            or sample_rate_hz != self._x_cache_sr
            or self._x_axis.size != n_samples
        ):
            self._x_cache_len = n_samples
            self._x_cache_sr = sample_rate_hz
            self._x_axis = np.arange(n_samples, dtype=np.float32) * (1000.0 / sample_rate_hz)
            x_max = max(1.0, float(self._x_axis[-1]))
            self.zoom_plot.setXRange(0.0, x_max, padding=0.02)
            for p in self.snap_plots.values():
                p.setXRange(0.0, x_max, padding=0.02)
        return self._x_axis

    def _set_empty_hint(self, is_active: bool, sealed: bool) -> None:
        """右侧无单元窗时的占位说明：区分“未激活”和“已激活但暂无 Spike”。"""
        if self.disabled:
            text = "此通道在 RHX 中已禁用，请先启用该道并打开高通波形输出"
        elif self.output_missing:
            text = "需要在 RHX 里打开这一路的输出（高通波形）"
        elif is_active:
            text = "本段未检出本地尖峰" if sealed else "已加入观察，等待 Spike（尖峰）数据"
        elif not self.join_btn.isHidden():
            text = "尚未观察。点上方「加入观察」即可接收本道波形。"
        else:
            text = "连接数据源后选择要观察的通道"
        if text != self._empty_hint:
            self._empty_hint = text
            self._snap_empty_label.setText(text)

    def _select_unit(self, uid: int) -> None:
        if uid <= 0:
            return
        self._selected = uid
        self._style_units()

    def _style_units(self) -> None:
        for uid, hdr in self.snap_headers.items():
            chosen = uid == self._selected
            border = "#F8FAFC" if chosen else "#555555"
            style = (
                "color: white; font-size: 12px; font-weight: 600; background: #000000;"
                f"border: 1px solid {border}; padding: 1px 3px;"
            )
            hdr.setText(self._titles.get(uid, f"U{uid}") + ("  已选中" if chosen else ""))
            if hdr.styleSheet() == style:
                continue
            hdr.setStyleSheet(style)
            if uid > 0:
                curve = self.zoom_tpl_curves[uid]
                curve.setZValue(30 if chosen else 12)
                curve.setPen(
                    pg.mkPen(
                        "#FFFFFF" if chosen else get_unit_color_rgba(uid),
                        width=2.2 if chosen else 1.5,
                    )
                )

    def _update_titles(self, epoch: EpochSnapshot | None, ch: int) -> None:
        row = epoch.channels[ch] if epoch and ch < len(epoch.channels) else None
        groups = {}
        if row:
            joint = epoch.grouping != "单通道独立"
            groups = {u.unit_id: u for u in epoch.units_by_channel.get(ch, ())}
        for uid in self.snap_headers:
            if uid == 0:
                n = row.unassigned if row else 0
                reasons = " · ".join(
                    f"{reason} {count}" for i, reason, count in epoch.u0_counts if i == ch
                ) if row else ""
                self._titles[uid] = f"U0  未分组 · {n} 峰" + (f"\n{reasons}" if reasons else "")
                self.snap_headers[uid].setToolTip(reasons or "本段未分组峰")
                continue
            unit = groups.get(uid)
            label = f"{unit_glyph(uid)} U{uid}"
            if unit:
                rate = "未知" if unit.local_rate_hz is None else f"{unit.local_rate_hz:.2f} Hz"
                scope = "联合" if joint else ""
                self._titles[uid] = (
                    f"{label}  {scope}{unit.n_spikes} 峰 · {rate}\n{GRADE_NAMES[unit.grade_code]}"
                )
                self.snap_headers[uid].setToolTip(
                    "点击高亮均值。U 是组号。峰数和发放率为本段累计。" + unit.grade_reason
                )
            else:
                self._titles[uid] = f"{label}  本段暂无统计"
        self._style_units()

    def _refresh_spectra(self, state: UIStateStore, ch: int) -> None:
        voltage, ticks = state.spectral_window(ch)
        fs = state.sample_rate_hz
        duration = len(voltage) / fs
        ready = duration >= 0.1
        time_text = f"近 {duration:.2f} 秒" if ready else "等待连续有效电压"
        self.voltage_plot.setTitle(
            f"本道电压功率谱 · {time_text} · 虚线 50 Hz 奇次谐波", color=PLOT_MUTED, size="9pt"
        )
        rhythm = time_text if len(ticks) >= 2 or not ready else "有效窗内少于 2 峰"
        self.event_plot.setTitle(
            f"本道事件节律谱 · {rhythm} · 本地检出", color=PLOT_MUTED, size="9pt"
        )
        if not ready:
            self.voltage_curve.setData([], [])
            self.event_curve.setData([], [])
            return
        freq, power = periodogram(voltage, fs, window="hann")
        keep = (freq > 0) & (freq <= 3000)
        self.voltage_curve.setData(freq[keep], 10 * np.log10(np.maximum(power[keep], 1e-12)))
        if len(ticks) < 2:
            self.event_curve.setData([], [])
            return
        # 每毫秒的本地峰数，包含未分组峰；只使用完整的毫秒窗。
        bins = int(duration * 1000)
        counts = np.bincount((ticks * 1000 / fs).astype(int), minlength=bins)[:bins]
        freq, power = periodogram(counts * 1000.0, 1000.0, window="hann")
        keep = (freq > 0) & (freq <= 200)
        self.event_curve.setData(freq[keep], 10 * np.log10(np.maximum(power[keep], 1e-12)))

    def refresh_from_state(
        self,
        state: UIStateStore,
        rates_hz: np.ndarray,
        epoch: EpochSnapshot | None = None,
        metric: str = "本地",
        default_threshold: float = -50.0,
    ) -> None:
        """Refresh the independent viewer and keep preview size separate from epoch totals."""
        self._sync_channel_items(state)
        ch = self._channel_index
        self.identity_label.setText(state.channel_identity(ch))
        snap = state.get_channel_snapshot(ch, detail=True)
        self.zoom_empty_text.setVisible(not snap.raw_waveforms and not snap.templates)
        trace_snap = state.get_channel_trace_snapshot(ch, max_points=2000)
        if trace_snap.version != self._last_trace_version:
            self._last_trace_version = trace_snap.version
            if trace_snap.samples_uv.size > 0:
                tx = np.linspace(
                    0.0,
                    max(1e-3, trace_snap.duration_s),
                    trace_snap.samples_uv.size,
                    dtype=np.float32,
                )
                self.trace_curve.setData(tx, trace_snap.samples_uv)
                self.trace_plot.setXRange(0.0, float(tx[-1]), padding=0.01)
            else:
                self.trace_curve.setData([], [])

        row = epoch.channels[ch] if epoch and ch < len(epoch.channels) else None
        rate = rates_hz[ch] if 0 <= ch < rates_hz.size else np.nan
        value = format_firing_rate(rate)
        selected = ch in state.get_active_channels()
        active = selected or bool(trace_snap.samples_uv.size)
        connected = state.get_status_snapshot().connected
        self.disabled = not state.channel_enabled(ch)
        missing = self.output_missing or self.disabled
        self.join_btn.setVisible(connected and not selected and not missing)
        self._set_empty_hint(active, bool(epoch and epoch.sealed))
        if row and row.status == "已屏蔽" and not missing:
            self._snap_empty_label.setText("已屏蔽 · 可在预处理菜单核对坏道设置")
            self._empty_hint = ""
        threshold = state.get_channel_threshold(ch, default_threshold)
        if threshold != self._threshold_uv:
            self.set_threshold_uv(threshold)
        mode = "本道独立" if self.independent else "跟随"
        self.threshold_label.setText(f"{mode} {threshold:.1f} µV")
        editable = self.can_edit and active and connected and not missing
        self.minus_btn.setEnabled(editable)
        self.plus_btn.setEnabled(editable)
        self.follow_btn.setEnabled(editable and self.independent)
        status = "未激活" if not active else row.status if row else "等待数据"
        if status == "无事件":
            status = "本地无峰"
        if epoch and epoch.sealed and status == "观察中":
            status = "已结束"
        if missing:
            status = "RHX 已禁用" if self.disabled else "RHX 未开输出"
        self._info_label.setText(f"本段{metric} {value}  ·  {status}")
        now = time.monotonic()
        if now - self._last_spectrum_t >= 0.5 or epoch is not self._last_epoch:
            self._refresh_spectra(state, ch)
            self._last_spectrum_t = now

        if snap.version == self._last_channel_version and epoch is self._last_epoch:
            return

        detail = state.get_channel_detail_snapshot(ch)
        wanted = set(snap.unit_waveforms) | {tpl.unit_id for tpl in snap.templates}
        wanted.update(detail.timestamps_by_unit)
        wanted.update(detail.feature_coords_by_unit)
        if row:
            wanted.update(u.unit_id for u in epoch.units_by_channel.get(ch, ()))
            if row.unassigned:
                wanted.add(0)

        self._ensure_units(wanted)
        self._last_channel_version = snap.version

        sample_len = 0
        if snap.raw_waveforms:
            sample_len = snap.raw_waveforms[0].shape[0]
        elif snap.templates:
            sample_len = snap.templates[0].mean_waveform_uv.shape[0]

        if sample_len <= 0:
            self._set_curve_data("zoom_unsorted", self.zoom_unsorted_curve, [], [])
            for uid in list(self.zoom_unit_curves):
                self._set_curve_data(f"zoom_u{uid}", self.zoom_unit_curves[uid], [], [])
                self._set_curve_data(f"zoom_t{uid}", self.zoom_tpl_curves[uid], [], [])
            for uid in list(self.snap_wave_curves):
                self._set_curve_data(f"snap_u{uid}", self.snap_wave_curves[uid], [], [])
                self._set_curve_data(f"snap_t{uid}", self.snap_tpl_curves[uid], [], [])
        else:
            x_axis = self._get_x_axis(sample_len, snap.sample_rate_hz)
            self._update_auto_y_range(snap.raw_waveforms[-MAX_SNAP_WAVEFORMS:])

            u0_wfs = snap.unit_waveforms.get(0, [])[-MAX_SNAP_WAVEFORMS:]
            if self._show_unsorted and u0_wfs:
                ux, uy = build_nan_joined_curves(u0_wfs, x_axis)
                self._set_curve_data(
                    "zoom_unsorted", self.zoom_unsorted_curve, ux, uy, connect="finite"
                )
            else:
                self._set_curve_data("zoom_unsorted", self.zoom_unsorted_curve, [], [])

            if 0 in self.snap_wave_curves:
                s0x, s0y = build_nan_joined_curves(u0_wfs, x_axis)
                self._set_curve_data(
                    "snap_u0", self.snap_wave_curves[0], s0x, s0y, connect="finite"
                )
                self._set_curve_data("snap_t0", self.snap_tpl_curves[0], [], [])
            tpl_by_uid = {tpl.unit_id: tpl for tpl in snap.templates}
            for uid in sorted(u for u in self.zoom_unit_curves if u > 0):
                wfs = snap.unit_waveforms.get(uid, [])[-MAX_SNAP_WAVEFORMS:]
                if wfs:
                    cx, cy = build_nan_joined_curves(wfs, x_axis)
                    self._set_curve_data(
                        f"zoom_u{uid}", self.zoom_unit_curves[uid], cx, cy, connect="finite"
                    )
                    self._set_curve_data(
                        f"snap_u{uid}", self.snap_wave_curves[uid], cx, cy, connect="finite"
                    )
                else:
                    self._set_curve_data(f"zoom_u{uid}", self.zoom_unit_curves[uid], [], [])
                    self._set_curve_data(f"snap_u{uid}", self.snap_wave_curves[uid], [], [])

                tpl = tpl_by_uid.get(uid)
                mean = (
                    np.mean(wfs, axis=0)
                    if wfs
                    else (tpl.mean_waveform_uv if tpl is not None else None)
                )
                for key, curve in (
                    ("zoom", self.zoom_tpl_curves[uid]),
                    ("snap", self.snap_tpl_curves[uid]),
                ):
                    if mean is not None and mean.size == sample_len:
                        self._set_curve_data(f"{key}_t{uid}", curve, x_axis, mean)
                    else:
                        self._set_curve_data(f"{key}_t{uid}", curve, [], [])

        self._update_titles(epoch, ch)
        self._last_epoch = epoch

        # 更新 3D 特征簇散点图（2 维展示）
        has_pts = False
        for uid in list(self.pca_scatters):
            coords = detail.feature_coords_by_unit.get(uid)
            if coords is not None and coords.size >= 2:
                self.pca_scatters[uid].setData(x=coords[:, 0], y=coords[:, 1])
                has_pts = True
            else:
                self.pca_scatters[uid].setData(x=[], y=[])

        center_spots: list[dict] = []
        for tpl in detail.templates:
            if tpl.feature_center is not None and tpl.feature_center.size >= 2:
                rgba = get_unit_color_rgba(tpl.unit_id, 255)
                center_spots.append(
                    {
                        "pos": (float(tpl.feature_center[0]), float(tpl.feature_center[1])),
                        "pen": pg.mkPen("#FFFFFF", width=1.8),
                        "brush": pg.mkBrush(*rgba),
                    }
                )
                has_pts = True
        self.pca_centers.setData(center_spots)
        self.pca_empty_text.setVisible(not has_pts)




