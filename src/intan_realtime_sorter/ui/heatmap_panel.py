"""左侧 1024 通道全局活跃度热图与跨区智能搜索/筛选面板。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.types import ChannelConfig
from .state import parse_channel_query
from .theme import (
    ACCENT_DANGER,
    ACCENT_PRIMARY,
    BG_INPUT,
    BORDER_COLOR,
    TEXT_MUTED,
    build_heatmap_lut,
)


class HeatmapOverviewPanel(QFrame):
    """1024 通道实时发放率热图（Port A–H / 32×32）与智能通道筛选栏。"""

    channelsSelected = Signal(list)
    topNRequested = Signal(int)
    sortedOnlyRequested = Signal()
    resetChannelsRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")

        self._num_channels = 1024
        self._cols = 32
        self._rows = 32
        self._grid_size = 16
        self._channels: list[ChannelConfig] = []
        self._active_channels: list[int] = list(range(16))
        self._last_rates = np.zeros(1024, dtype=np.float32)
        self._last_unit_counts: dict[int, int] = {}

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        title = QLabel("1024 通道全局总览 (Port A–H / 32×32)")
        title.setStyleSheet("font-size: 13px; font-weight: 600;")
        self._summary_label = QLabel("激活: 16 通道")
        self._summary_label.setObjectName("MutedLabel")
        header_row.addWidget(title)
        header_row.addStretch(1)
        header_row.addWidget(self._summary_label)
        layout.addLayout(header_row)

        # pyqtgraph 热图画布
        self._graphics = pg.GraphicsLayoutWidget()
        self._graphics.setBackground(BG_INPUT)
        self._plot = self._graphics.addPlot()
        self._plot.setAspectLocked(True)
        self._plot.invertY(True)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.hideButtons()
        self._plot.setMenuEnabled(False)
        self._plot.setXRange(0, 32, padding=0.02)
        self._plot.setYRange(0, 32, padding=0.02)

        y_ticks = [(2 + i * 4, f"Port {chr(65 + i)}") for i in range(8)]
        x_ticks = [(0, "0"), (8, "8"), (16, "16"), (24, "24"), (31, "31")]
        self._plot.getAxis("left").setTicks([y_ticks])
        self._plot.getAxis("bottom").setTicks([x_ticks])
        self._plot.getAxis("left").setWidth(52)
        self._plot.getAxis("left").setPen(pg.mkPen(BORDER_COLOR))
        self._plot.getAxis("bottom").setPen(pg.mkPen(BORDER_COLOR))

        self._image_item = pg.ImageItem(axisOrder="row-major")
        self._image_item.setLookupTable(build_heatmap_lut())
        self._image_item.setImage(np.zeros((32, 32), dtype=np.float32), autoLevels=False)
        self._image_item.setLevels([0.0, 10.0])
        self._plot.addItem(self._image_item)

        # Port 分界虚线
        for row_sep in range(4, 32, 4):
            sep = pg.InfiniteLine(
                pos=row_sep,
                angle=0,
                pen=pg.mkPen("#3B475A", width=1, style=Qt.PenStyle.DashLine),
            )
            self._plot.addItem(sep)

        self._active_scatter = pg.ScatterPlotItem(
            size=9,
            symbol="s",
            pen=pg.mkPen(ACCENT_PRIMARY, width=1.6),
            brush=pg.mkBrush(0, 0, 0, 0),
        )
        self._active_scatter.setZValue(10)
        self._plot.addItem(self._active_scatter)

        self._plot.scene().sigMouseClicked.connect(self._on_scene_clicked)
        self._plot.scene().sigMouseMoved.connect(self._on_mouse_moved)

        layout.addWidget(self._graphics, stretch=1)

        self._hover_label = QLabel("悬停通道：—（点击热图区块切换观察通道，Shift+点击单选增减）")
        self._hover_label.setObjectName("MutedLabel")
        layout.addWidget(self._hover_label)

        # 搜索与智能筛选栏
        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("输入通道号或名称，如 0, 5, 33, 142 或 A-005, B-012")
        self.search_input.returnPressed.connect(self.apply_search_query)
        self.apply_search_btn = QPushButton("筛选")
        self.apply_search_btn.setObjectName("PrimaryButton")
        self.apply_search_btn.clicked.connect(self.apply_search_query)
        search_row.addWidget(self.search_input, stretch=1)
        search_row.addWidget(self.apply_search_btn)
        layout.addLayout(search_row)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)
        self.top16_btn = QPushButton("Top 16")
        self.top16_btn.clicked.connect(lambda: self.topNRequested.emit(16))
        self.top32_btn = QPushButton("Top 32")
        self.top32_btn.clicked.connect(lambda: self.topNRequested.emit(32))
        self.sorted_only_btn = QPushButton("仅看已分选")
        self.sorted_only_btn.clicked.connect(self.sortedOnlyRequested.emit)
        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self.resetChannelsRequested.emit)
        quick_row.addWidget(self.top16_btn)
        quick_row.addWidget(self.top32_btn)
        quick_row.addWidget(self.sorted_only_btn)
        quick_row.addWidget(self.reset_btn)
        layout.addLayout(quick_row)

        self.filter_hint_label = QLabel("当前：默认前 16 通道（0–15）")
        self.filter_hint_label.setWordWrap(True)
        self.filter_hint_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(self.filter_hint_label)

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels = list(channels)
        self._num_channels = max(1, len(self._channels))
        self._rows = max(1, (self._num_channels + self._cols - 1) // self._cols)
        self._plot.setXRange(0, self._cols, padding=0.02)
        self._plot.setYRange(0, self._rows, padding=0.02)

    def set_grid_size(self, grid_size: int) -> None:
        self._grid_size = max(1, int(grid_size))

    def set_filter_hint(self, text: str, is_error: bool = False) -> None:
        color = ACCENT_DANGER if is_error else TEXT_MUTED
        self.filter_hint_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.filter_hint_label.setText(text)

    def apply_search_query(self) -> None:
        query = self.search_input.text()
        try:
            selected = parse_channel_query(
                query,
                self._channels,
                max_select=self._grid_size,
            )
        except ValueError as exc:
            self.set_filter_hint(str(exc), is_error=True)
            return

        preview = f"{selected[:8]}{'...' if len(selected) > 8 else ''}"
        self.set_filter_hint(f"跨区筛选 {len(selected)} 通道：{preview}")
        self.channelsSelected.emit(selected)

    def update_heatmap(
        self,
        rates_hz: np.ndarray,
        active_channels: Sequence[int],
        unit_counts: Mapping[int, int] | None = None,
    ) -> None:
        self._last_rates = rates_hz
        self._active_channels = [int(ch) for ch in active_channels]
        if unit_counts is not None:
            self._last_unit_counts = dict(unit_counts)

        grid = np.zeros(self._rows * self._cols, dtype=np.float32)
        n_copy = min(rates_hz.size, grid.size)
        if n_copy > 0:
            grid[:n_copy] = rates_hz[:n_copy]
        mat = grid.reshape(self._rows, self._cols)

        max_rate = max(10.0, float(np.max(mat)) if mat.size else 10.0)
        self._image_item.setImage(mat, autoLevels=False)
        self._image_item.setLevels([0.0, max_rate])

        if self._active_channels:
            xs = np.asarray(
                [ch % self._cols + 0.5 for ch in self._active_channels], dtype=np.float32
            )
            ys = np.asarray(
                [ch // self._cols + 0.5 for ch in self._active_channels], dtype=np.float32
            )
            self._active_scatter.setData(x=xs, y=ys)
        else:
            self._active_scatter.setData(x=[], y=[])

        self._summary_label.setText(f"激活: {len(self._active_channels)} 通道")

    def _channel_from_scene_pos(self, scene_pos) -> int | None:
        if not self._plot.sceneBoundingRect().contains(scene_pos):
            return None
        view_pos = self._plot.vb.mapSceneToView(scene_pos)
        col = int(np.floor(view_pos.x()))
        row = int(np.floor(view_pos.y()))
        if col < 0 or col >= self._cols or row < 0 or row >= self._rows:
            return None
        ch = row * self._cols + col
        if 0 <= ch < self._num_channels:
            return ch
        return None

    def _on_scene_clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        ch = self._channel_from_scene_pos(event.scenePos())
        if ch is None:
            return

        modifiers = event.modifiers()
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            current = list(self._active_channels)
            if ch in current and len(current) > 1:
                current.remove(ch)
            elif ch not in current:
                current.append(ch)
                current = current[-self._grid_size :]
            selected = current
        else:
            start = (ch // self._grid_size) * self._grid_size
            end = min(self._num_channels, start + self._grid_size)
            start = max(0, end - self._grid_size)
            selected = list(range(start, end))

        self.set_filter_hint(
            f"已选热图区块：{selected[0]}–{selected[-1]}（共 {len(selected)} 通道）"
        )
        self.channelsSelected.emit(selected)

    def _on_mouse_moved(self, scene_pos) -> None:
        ch = self._channel_from_scene_pos(scene_pos)
        if ch is None:
            return
        name = (
            self._channels[ch].native_name
            if 0 <= ch < len(self._channels)
            else f"Ch-{ch:03d}"
        )
        rate = float(self._last_rates[ch]) if 0 <= ch < self._last_rates.size else 0.0
        units = self._last_unit_counts.get(ch, 0)
        self._hover_label.setText(f"悬停：{name} (Ch {ch}) | 发放率 {rate:.1f} Hz | 单元 {units}")
