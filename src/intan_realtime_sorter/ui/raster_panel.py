"""右侧下半区：多通道分选单元联合时间轴 Raster 视图（按全局 timestamp 对齐）。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QFont, QPainterPath
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .state import MAX_DISPLAY_UNITS, UIStateStore
from .theme import BG_INPUT, BORDER_COLOR, TEXT_MUTED, get_unit_color_rgba

ROW_HEIGHT_PX = 22


def _build_raster_tick_symbol() -> QPainterPath:
    """构造竖线形状的 Raster 脉冲标记符号。"""
    path = QPainterPath()
    path.moveTo(0.0, -0.4)
    path.lineTo(0.0, 0.4)
    return path


class JointRasterPanel(QFrame):
    """基于全局采样点 timestamp 对齐的跨通道神经元群体发放栅格图。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self._collapsed = False
        self._window_seconds = 2.0
        self._include_unsorted = True
        self._tick_symbol = _build_raster_tick_symbol()
        self._last_row_labels: list[str] = []
        self._last_raster_version = -1
        self._last_active_tuple: tuple[int, ...] = ()
        self._last_window_seconds = -1.0
        self._last_include_unsorted: bool | None = None
        self._bucket_has_data: dict[int, bool] = {}

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("多通道分选单元联合时间轴 Raster")
        title.setStyleSheet("font-size: 13px; font-weight: 600;")
        header.addWidget(title)

        self._info_label = QLabel("对齐基准: 硬件 timestamp")
        self._info_label.setObjectName("MutedLabel")
        header.addWidget(self._info_label)
        header.addStretch(1)

        header.addWidget(QLabel("时间窗："))
        self.window_combo = QComboBox()
        self.window_combo.addItem("1 秒", 1.0)
        self.window_combo.addItem("2 秒", 2.0)
        self.window_combo.addItem("5 秒", 5.0)
        self.window_combo.addItem("10 秒", 10.0)
        self.window_combo.setCurrentIndex(1)
        self.window_combo.currentIndexChanged.connect(self._on_window_changed)
        header.addWidget(self.window_combo)

        self.unsorted_check = QCheckBox("显示未分选触发")
        self.unsorted_check.setChecked(True)
        self.unsorted_check.toggled.connect(self._on_unsorted_toggled)
        header.addWidget(self.unsorted_check)

        self.collapse_btn = QPushButton("收起")
        self.collapse_btn.clicked.connect(self.toggle_collapsed)
        header.addWidget(self.collapse_btn)
        layout.addLayout(header)

        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(BG_INPUT)
        self.plot_widget.setMinimumHeight(200)
        self.plot_widget.setLabel("bottom", "全局硬件时间 (s)", color=TEXT_MUTED)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.14)
        self.plot_widget.setMouseEnabled(x=False, y=False)
        self.plot_widget.hideButtons()
        self.plot_widget.setMenuEnabled(False)

        tick_font = QFont()
        tick_font.setPointSize(9)
        left_axis = self.plot_widget.getAxis("left")
        bottom_axis = self.plot_widget.getAxis("bottom")
        left_axis.setPen(pg.mkPen(BORDER_COLOR))
        bottom_axis.setPen(pg.mkPen(BORDER_COLOR))
        left_axis.setTickFont(tick_font)
        bottom_axis.setTickFont(tick_font)
        left_axis.setWidth(78)

        # 按 unit_id 预分配固定数量 ScatterPlotItem，单次 C++ 批量渲染，避免逐点 mkPen 卡顿
        self._scatter_items: dict[int, pg.ScatterPlotItem] = {}
        for uid in range(0, MAX_DISPLAY_UNITS + 1):
            item = pg.ScatterPlotItem(
                size=12,
                symbol=self._tick_symbol,
                pxMode=True,
                pen=pg.mkPen(*get_unit_color_rgba(uid, 235), width=1.6),
                brush=None,
            )
            item.setZValue(1 if uid == 0 else (2 + uid))
            self.plot_widget.addItem(item)
            self._scatter_items[uid] = item
            self._bucket_has_data[uid] = False

        self.scatter = self._scatter_items[0]
        self._scroll_area.setWidget(self.plot_widget)
        layout.addWidget(self._scroll_area, stretch=1)

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def toggle_collapsed(self) -> None:
        self._collapsed = not self._collapsed
        self._scroll_area.setVisible(not self._collapsed)
        self.collapse_btn.setText("展开" if self._collapsed else "收起")
        if self._collapsed:
            self.setMaximumHeight(44)
        else:
            self.setMaximumHeight(16777215)
            self._last_raster_version = -1

    def _on_window_changed(self) -> None:
        self._window_seconds = float(self.window_combo.currentData() or 2.0)

    def _on_unsorted_toggled(self, checked: bool) -> None:
        self._include_unsorted = bool(checked)

    def refresh_from_state(
        self,
        state: UIStateStore,
        active_channels: Sequence[int],
    ) -> None:
        if self._collapsed:
            return

        active_tuple = tuple(int(ch) for ch in active_channels)
        cur_version = state.raster_version
        if (
            cur_version == self._last_raster_version
            and active_tuple == self._last_active_tuple
            and self._window_seconds == self._last_window_seconds
            and self._include_unsorted == self._last_include_unsorted
        ):
            return

        snap = state.get_raster_snapshot(
            active_channels=active_tuple,
            window_seconds=self._window_seconds,
            include_unsorted=self._include_unsorted,
        )
        self._last_raster_version = snap.version
        self._last_active_tuple = active_tuple
        self._last_window_seconds = self._window_seconds
        self._last_include_unsorted = self._include_unsorted

        if snap.row_labels != self._last_row_labels:
            self._last_row_labels = list(snap.row_labels)
            ticks = [(float(idx), label) for idx, label in enumerate(snap.row_labels)]
            self.plot_widget.getAxis("left").setTicks([ticks])
            n_rows = max(1, len(snap.row_labels))
            self.plot_widget.setMinimumHeight(max(170, n_rows * ROW_HEIGHT_PX + 54))
            self.plot_widget.setYRange(-0.6, n_rows - 0.4, padding=0.02)

        self.plot_widget.setXRange(snap.window_start_s, snap.window_end_s, padding=0.01)

        count_label = "缓存脉冲" if snap.history_truncated else "窗口内脉冲"
        info = f"单元轨道: {len(snap.row_labels)} | {count_label}: {snap.event_count}"
        if snap.x_seconds.size < snap.event_count:
            info += f"（抽样显示 {snap.x_seconds.size}）"
        if snap.history_truncated:
            info += " | 部分历史已覆盖"
        self._info_label.setText(info)

        if snap.x_seconds.size == 0:
            for uid, item in self._scatter_items.items():
                if self._bucket_has_data[uid]:
                    item.setData(x=[], y=[])
                    self._bucket_has_data[uid] = False
            return

        uids = snap.point_unit_ids
        buckets = np.where(uids <= 0, 0, ((uids - 1) % MAX_DISPLAY_UNITS) + 1)
        for uid, item in self._scatter_items.items():
            mask = buckets == uid
            if np.any(mask):
                item.setData(x=snap.x_seconds[mask], y=snap.y_rows[mask])
                self._bucket_has_data[uid] = True
            elif self._bucket_has_data[uid]:
                item.setData(x=[], y=[])
                self._bucket_has_data[uid] = False
