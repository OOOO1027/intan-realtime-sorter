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
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .state import UIStateStore, build_nan_joined_curves
from .theme import (
    BG_PLOT,
    BORDER_COLOR,
    PLOT_BORDER,
    PLOT_FG,
    PLOT_MUTED,
    combo_style_rules,
    get_unit_color_hex,
    get_unit_color_rgba,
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

        self._setup_ui()

    @property
    def focused_channel(self) -> int:
        return self._channel_index

    def _setup_ui(self) -> None:
        # 整个标签页内容区统一为纯黑底 + 浅色文字（控件仍保持白底黑字）
        self.setStyleSheet(
            f"""
            QFrame#PanelCard {{ background-color: {BG_PLOT}; border: none; border-radius: 0px; }}
            QFrame#SnapStatsPanel {{ background-color: {BG_PLOT}; border: none; }}
            QWidget {{ background-color: {BG_PLOT}; color: {PLOT_FG}; }}
            QLabel {{ background: transparent; color: {PLOT_FG}; }}
            QToolTip {{ color: #000000; background-color: #F5F5F5;
                        border: 1px solid #ADADAD; padding: 3px 5px; }}
            {combo_style_rules()}
            QScrollArea {{ background-color: {BG_PLOT}; }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 通道选择下拉框（放到右侧顶部）：只决定本面板看哪一路，不改变左侧通道选择
        header = QHBoxLayout()
        header.setSpacing(8)
        ch_label = QLabel("通道")
        ch_label.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 12px;")
        header.addWidget(ch_label)

        self.channel_combo = QComboBox()
        self.channel_combo.setEditable(False)
        self.channel_combo.setMaxVisibleItems(18)
        self.channel_combo.setMinimumWidth(200)
        self.channel_combo.setMaximumWidth(280)
        self.channel_combo.setToolTip(
            "选择本面板要看的通道（仅影响这个面板，不改变左侧激活通道、也不影响采集）"
        )
        self.channel_combo.activated.connect(self._on_channel_combo_activated)
        header.addWidget(self.channel_combo)
        header.addStretch(1)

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

        # 2. 中间两栏并排：左 放大叠加波形 | 右 3D 特征簇（2 维展示）
        middle_row = QHBoxLayout()
        middle_row.setSpacing(6)

        # 2A. 放大叠加图
        self.zoom_plot = pg.PlotWidget()
        self.zoom_plot.setBackground(BG_PLOT)
        self.zoom_plot.setMinimumHeight(175)
        self.zoom_plot.setTitle("叠加波形", color=PLOT_MUTED, size="9pt")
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
        self.zoom_empty_text = pg.TextItem(
            text="暂无波形", color=PLOT_MUTED, anchor=(0.0, 0.5)
        )
        self.zoom_plot.addItem(self.zoom_empty_text)
        self.zoom_empty_text.setPos(0.02, 0.0)
        middle_row.addWidget(self.zoom_plot, stretch=1)

        # 2B. 3D PCA 特征空间散点图（取前两维展示）
        self.pca_plot = pg.PlotWidget()
        self.pca_plot.setBackground(BG_PLOT)
        self.pca_plot.setStyleSheet(
            f"QGraphicsView {{ border: 1px solid {PLOT_BORDER}; border-radius: 2px; }}"
        )
        self.pca_plot.setMinimumHeight(175)
        self.pca_plot.setTitle("3D 特征簇（2 维展示）", color=PLOT_MUTED, size="9pt")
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
        middle_row.addWidget(self.pca_plot, stretch=1)

        # 3. 底部：U0 + 动态 Unit 小窗，横向一排展示（横向滚动）
        self.snap_scroll = QScrollArea()
        # 固定尺寸的 unit 窗：不随视口拉伸，超出宽度时横向滚动。
        self.snap_scroll.setWidgetResizable(False)
        self.snap_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.snap_scroll.setFixedHeight(185)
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
        self.snap_stats: dict[int, dict] = {}
        self.snap_wave_curves: dict[int, pg.PlotDataItem] = {}
        self.snap_tpl_curves: dict[int, pg.PlotDataItem] = {}
        self.snap_headers: dict[int, QLabel] = {}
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
        self._snap_layout.addWidget(self._snap_empty_label, 0, 0)

        body_layout.addLayout(middle_row, stretch=1)
        body_layout.addWidget(self.snap_scroll)

        # 左侧统计块（仿多通道视图）：发放率/已分选单元等移入此处。
        stats_panel = QFrame()
        stats_panel.setObjectName("SnapStatsPanel")
        stats_panel.setMinimumWidth(200)
        stats_panel.setMaximumWidth(320)
        stats_layout = QVBoxLayout(stats_panel)
        stats_layout.setContentsMargins(10, 10, 10, 10)
        stats_layout.setSpacing(2)
        stats_title = QLabel("单通道统计")
        stats_title.setWordWrap(True)
        stats_title.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 15px; font-weight: 600;")
        stats_layout.addWidget(stats_title)
        stats_layout.addSpacing(6)

        self.stat_labels: dict[str, QLabel] = {}
        self.stat_values: dict[str, QLabel] = {}
        for key, text in (
            ("spikes", "检测 Spike 数"),
            ("units", "已分选单元"),
            ("rate", "发放率"),
            ("noise", "噪声 σ"),
            ("std", "波形标准差"),
            ("amplitude", "波形幅值"),
        ):
            name = QLabel(text)
            name.setWordWrap(True)
            name.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 13px;")
            value = QLabel("—")
            value.setWordWrap(True)
            value.setStyleSheet(f"color: {PLOT_FG}; font-size: 20px; font-weight: 600;")
            stats_layout.addWidget(name)
            stats_layout.addWidget(value)
            stats_layout.addSpacing(8)
            self.stat_labels[key] = name
            self.stat_values[key] = value
        stats_layout.addStretch(1)

        # 右侧：顶部通道选择 + 内容（trace/中间并排/底部 unit）；左侧统计块直通到顶。
        right_side = QWidget()
        right_layout = QVBoxLayout(right_side)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(5)
        right_layout.addLayout(header)
        right_layout.addWidget(self._body, stretch=1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("SnapViewPage")
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(stats_panel)
        splitter.addWidget(right_side)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([200, 920])
        root.addWidget(splitter, stretch=1)

        self._apply_y_range(-100.0, 80.0)

    def _create_unit_slot(self, uid: int) -> dict:
        """创建一套单元展示控件（放大曲线、PCA 散点、Snaps 小窗），供槽位复用。"""
        box = QFrame()
        box.setFixedSize(300, 160)  # 加宽以容纳右侧统计副窗；横向一排，超宽滚动
        box.setStyleSheet(f"border: 1px solid #555555; background-color: {BG_PLOT};")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(2, 2, 2, 2)
        box_layout.setSpacing(1)

        hdr_color = PLOT_MUTED if uid == 0 else get_unit_color_hex(uid)
        hdr_title = "U0 离群" if uid == 0 else f"Unit {uid}"
        header = QLabel(f"{hdr_title} (0)")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setStyleSheet(
            f"color: {hdr_color}; font-size: 10px; font-weight: 600; border: none;"
        )
        box_layout.addWidget(header)

        plot = pg.PlotWidget()
        plot.setBackground(BG_PLOT)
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

        # 右侧统计副窗（连着 unit 窗口）：每行一项信息。
        content_row = QHBoxLayout()
        content_row.setSpacing(3)
        content_row.addWidget(plot, stretch=1)
        stats_widget = QWidget()
        stats_widget.setFixedWidth(98)
        stats_layout = QVBoxLayout(stats_widget)
        stats_layout.setContentsMargins(2, 2, 2, 2)
        stats_layout.setSpacing(3)
        stat_labels: dict[str, QLabel] = {}
        for key, name in (
            ("count", "数量"),
            ("ratio", "占比"),
            ("rate", "放电率"),
            ("std", "标准差"),
        ):
            lbl = QLabel(f"{name} —")
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color: {PLOT_FG}; font-size: 10px; border: none;")
            stats_layout.addWidget(lbl)
            stat_labels[key] = lbl
        stats_layout.addStretch(1)
        content_row.addWidget(stats_widget)
        box_layout.addLayout(content_row, stretch=1)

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
            "stats": stat_labels,
        }

    def _bind_unit_slot(self, slot: dict, uid: int) -> None:
        """把回收的槽位换绑到新 unit：更新标题/颜色并清掉旧数据。"""
        slot["uid"] = int(uid)
        hdr_color = PLOT_MUTED if uid == 0 else get_unit_color_hex(uid)
        hdr_title = "U0 离群" if uid == 0 else f"Unit {uid}"
        slot["header"].setText(f"{hdr_title} (0)")
        slot["header"].setStyleSheet(
            f"color: {hdr_color}; font-size: 10px; font-weight: 600; border: none;"
        )
        w_alpha = 115 if uid == 0 else 185
        slot["wave_curve"].setPen(pg.mkPen(get_unit_color_rgba(uid, w_alpha), width=1.0))
        slot["zoom_curve"].setPen(pg.mkPen(get_unit_color_rgba(uid, 150), width=1.0))
        slot["zoom_curve"].setZValue(2 + uid)
        slot["zoom_tpl_curve"].setZValue(10 + uid)
        alpha = 110 if uid == 0 else 220
        scatter = slot["scatter"]
        scatter.setBrush(pg.mkBrush(*get_unit_color_rgba(uid, alpha)))
        scatter.setSize(5 if uid == 0 else 6)
        scatter.setZValue(1 if uid == 0 else (2 + uid))
        for key in ("wave_curve", "tpl_curve", "zoom_curve", "zoom_tpl_curve", "scatter"):
            slot[key].setData([], [])
        slot["thr_line"].setValue(self._threshold_uv)
        for prefix in ("zoom_u", "zoom_t", "snap_u", "snap_t"):
            self._curve_nonempty[f"{prefix}{uid}"] = False
        for key, name in (
            ("count", "数量"), ("ratio", "占比"), ("rate", "放电率"), ("std", "标准差")
        ):
            slot["stats"][key].setText(f"{name} —")

    def _attach_unit_slot(self, slot: dict, uid: int) -> None:
        self.snap_boxes[uid] = slot["box"]
        self.snap_plots[uid] = slot["plot"]
        self.snap_stats[uid] = slot["stats"]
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
        self.snap_stats.pop(uid, None)
        self.snap_wave_curves.pop(uid, None)
        self.snap_tpl_curves.pop(uid, None)
        self.snap_headers.pop(uid, None)
        self.snap_thr_lines.pop(uid, None)
        if box is not None:
            self._snap_layout.removeWidget(box)
            box.hide()
        # 在线重聚类换号后，被移除 unit 的散点/曲线必须立即清空，
        # 否则旧颜色的特征点会残留在特征簇/叠加图里（与现存 unit 窗不一致）。
        if slot is not None:
            for key in ("wave_curve", "tpl_curve", "zoom_curve", "zoom_tpl_curve", "scatter"):
                slot[key].setData([], [])
        return slot

    def _reflow_snap_units(self) -> None:
        ordered = sorted(self.snap_plots)
        # 底部横向一排：每个 unit 占第 0 行的一列，固定 300px 宽（含统计副窗）。
        for index, uid in enumerate(ordered):
            self._snap_layout.addWidget(self.snap_boxes[uid], 0, index)
        if not ordered:
            self._snap_layout.addWidget(self._snap_empty_label, 0, 0)
        # 容器按内容定宽（不随视口拉伸）：总宽超出视口时由滚动区横向滚动。
        n = len(ordered)
        if n:
            self.snap_container.setFixedSize(4 + 304 * n, 168)
        else:
            self.snap_container.adjustSize()
        self._snap_layout.setRowStretch(0, 1)

    def _ensure_units(self, wanted: set[int]) -> None:
        """只保留真实存在的单元窗（U0 也只在有未分选片段时才出现）。

        在线重聚类会让 unit 编号频繁变化。单元窗、放大曲线和特征散点的控件按槽位
        复用：换绑到新 unit 而不是销毁后重建 pg.PlotWidget（与逐通道行视图同样的修复）。
        """
        wanted_set = {int(uid) for uid in wanted if int(uid) >= 0}
        if wanted_set == self._unit_set:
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

    def _set_empty_hint(self, is_active: bool) -> None:
        """右侧无单元窗时的占位说明：区分“未激活”和“已激活但暂无 Spike”。"""
        text = (
            "已激活，等待 Spike 数据…"
            if is_active
            else "该通道未激活：在左侧总览里选中它，才有波形与 Spike 数据"
        )
        if text != self._empty_hint:
            self._empty_hint = text
            self._snap_empty_label.setText(text)

    def _update_stats(
        self,
        rate: float,
        unit_count: int,
        spike_count: int,
        samples: np.ndarray,
    ) -> None:
        sv = self.stat_values
        sv["rate"].setText(f"{rate:.1f} Hz")
        sv["units"].setText(f"{unit_count}")
        sv["spikes"].setText(f"{spike_count}")
        if samples.size > 0:
            sub = samples[-12000::8]
            med = float(np.median(sub))
            sigma = 1.4826 * float(np.median(np.abs(sub - med)))
            sv["noise"].setText(f"{sigma:.1f} µV")
            sv["std"].setText(f"{float(np.std(sub)):.1f} µV")
            sv["amplitude"].setText(f"{float(np.percentile(np.abs(sub), 99.0)):.1f} µV")
        else:
            sv["noise"].setText("—")
            sv["std"].setText("—")
            sv["amplitude"].setText("—")

    def _update_unit_stats(self, uid: int, detail, snap, total_detail: int) -> None:
        """更新 unit 右侧统计副窗：数量/占比/放电率/波形标准差（每行一项）。"""
        stats = self.snap_stats.get(uid)
        if stats is None:
            return
        timestamps = detail.timestamps_by_unit.get(uid, ())
        count = len(timestamps)
        stats["count"].setText(f"数量 {count}")
        ratio = (count / total_detail * 100.0) if total_detail > 0 else 0.0
        stats["ratio"].setText(f"占比 {ratio:.1f}%")
        rate = 0.0
        if count >= 2:
            span = (max(timestamps) - min(timestamps)) / max(snap.sample_rate_hz, 1.0)
            if span > 1e-6:
                rate = count / span
        stats["rate"].setText(f"放电率 {rate:.1f}Hz")
        wfs = snap.unit_waveforms.get(uid, [])
        std = float(np.std(np.concatenate(wfs))) if wfs else 0.0
        stats["std"].setText(f"标准差 {std:.1f}µV")

    def refresh_from_state(self, state: UIStateStore, rates_hz: np.ndarray) -> None:
        self._sync_channel_items(state)

        # 本面板的通道只由自己的下拉框决定，不跟随左侧选择/热图点击。
        ch = self._channel_index

        snap = state.get_channel_snapshot(ch)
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

        rate = float(rates_hz[ch]) if 0 <= ch < rates_hz.size else 0.0
        version, unit_count = state.get_channel_version_and_unit_count(ch)
        is_active = ch in set(state.get_active_channels())

        self._update_stats(
            rate, unit_count, state.get_channel_spike_count(ch), trace_snap.samples_uv
        )

        self._set_empty_hint(is_active)

        # 只显示真实存在的单元：U0 也只有当该通道存在未分选片段时才出现。
        wanted: set[int] = set()
        wanted.update(int(uid) for uid in snap.unit_waveforms)
        wanted.update(int(tpl.unit_id) for tpl in snap.templates)
        self._ensure_units(wanted)

        if version == self._last_channel_version:
            return

        detail = state.get_channel_detail_snapshot(ch)
        wanted.update(int(uid) for uid in detail.timestamps_by_unit)
        wanted.update(int(uid) for uid in detail.feature_coords_by_unit)
        self._ensure_units(wanted)
        if snap.version == self._last_channel_version:
            return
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
                lbl = "U0 离群" if uid == 0 else f"Unit {uid}"
                self.snap_headers[uid].setText(f"{lbl} (0)")
        else:
            x_axis = self._get_x_axis(sample_len, snap.sample_rate_hz)
            self._update_auto_y_range(snap.raw_waveforms[-MAX_SNAP_WAVEFORMS:])
            total_detail = sum(len(ts) for ts in detail.timestamps_by_unit.values())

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
                self.snap_headers[0].setText(
                    f"U0 离群 ({len(snap.unit_waveforms.get(0, []))})"
                )
                self._update_unit_stats(0, detail, snap, total_detail)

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
                if tpl is not None and tpl.mean_waveform_uv.shape[0] == sample_len:
                    self._set_curve_data(
                        f"zoom_t{uid}", self.zoom_tpl_curves[uid], x_axis, tpl.mean_waveform_uv
                    )
                    self._set_curve_data(
                        f"snap_t{uid}", self.snap_tpl_curves[uid], x_axis, tpl.mean_waveform_uv
                    )
                else:
                    self._set_curve_data(f"zoom_t{uid}", self.zoom_tpl_curves[uid], [], [])
                    self._set_curve_data(f"snap_t{uid}", self.snap_tpl_curves[uid], [], [])

                total_u = len(detail.timestamps_by_unit.get(uid, ()))
                self.snap_headers[uid].setText(f"Unit {uid} ({total_u})")
                self._update_unit_stats(uid, detail, snap, total_detail)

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




