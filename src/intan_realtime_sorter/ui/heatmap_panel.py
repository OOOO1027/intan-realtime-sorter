"""左侧多通道全局活跃度热图（自适应 32–1024 通道）与跨区智能搜索/筛选面板。"""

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
from .state import parse_channel_query_with_warnings
from .theme import (
    ACCENT_DANGER,
    ACCENT_PRIMARY,
    ACCENT_WARNING,
    BG_INPUT,
    BORDER_COLOR,
    TEXT_MUTED,
    build_heatmap_lut,
)


def compute_heatmap_grid_dims(num_channels: int) -> tuple[int, int]:
    """根据实际通道总数计算自适应热图网格的 (列数, 行数)。"""
    n = max(1, int(num_channels))
    if n <= 16:
        cols = 4
    elif n <= 64:
        cols = 8
    elif n <= 256:
        cols = 16
    else:
        cols = 32
    rows = max(1, (n + cols - 1) // cols)
    return cols, rows


class HeatmapOverviewPanel(QFrame):
    """全局实时发放率热图（自适应通道数）与智能通道筛选栏。"""

    channelsSelected = Signal(list)
    channelClicked = Signal(int)
    topNRequested = Signal(int)
    sortedOnlyRequested = Signal()
    resetChannelsRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")

        self._num_channels = 1024
        self._cols, self._rows = compute_heatmap_grid_dims(self._num_channels)
        self._grid_size = 16
        self._channels: list[ChannelConfig] = []
        self._active_channels: list[int] = list(range(16))
        self._last_rates = np.zeros(1024, dtype=np.float32)
        self._last_unit_counts: dict[int, int] = {}
        self._last_active_tuple: tuple[int, ...] = ()
        self._last_max_rate: float = 10.0
        self._port_sep_lines: list[pg.InfiniteLine] = []

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        self._title_label = QLabel("1024 通道全局总览 (Port A–H / 32×32)")
        self._title_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        self._summary_label = QLabel("激活: 16 通道")
        self._summary_label.setObjectName("MutedLabel")
        header_row.addWidget(self._title_label)
        header_row.addStretch(1)
        header_row.addWidget(self._summary_label)
        layout.addLayout(header_row)

        # pyqtgraph 热图画布
        self._graphics = pg.GraphicsLayoutWidget()
        self._graphics.setBackground(BG_INPUT)
        self._plot = self._graphics.addPlot()
        self._plot.setAspectLocked(False)
        self._plot.invertY(True)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.vb.disableAutoRange()
        self._plot.hideButtons()
        self._plot.setMenuEnabled(False)

        self._plot.getAxis("left").setWidth(52)
        self._plot.getAxis("left").setPen(pg.mkPen(BORDER_COLOR))
        self._plot.getAxis("bottom").setPen(pg.mkPen(BORDER_COLOR))

        self._image_item = pg.ImageItem(axisOrder="row-major")
        self._image_item.setLookupTable(build_heatmap_lut())
        self._image_item.setLevels([0.0, 10.0])
        self._plot.addItem(self._image_item)

        self._active_scatter = pg.ScatterPlotItem(
            size=9,
            symbol="s",
            pen=pg.mkPen(ACCENT_PRIMARY, width=1.6),
            brush=pg.mkBrush(0, 0, 0, 0),
        )
        self._active_scatter.setZValue(10)
        self._plot.addItem(self._active_scatter)

        self._rebuild_grid_axes()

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
        self.search_input.setPlaceholderText("输入通道号或名称，如 0, 5, 17, 31 或 A-005, A-017")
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
        self.top64_btn = QPushButton("Top 64")
        self.top64_btn.clicked.connect(lambda: self.topNRequested.emit(64))
        self.sorted_only_btn = QPushButton("仅看已分选")
        self.sorted_only_btn.clicked.connect(self.sortedOnlyRequested.emit)
        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self.resetChannelsRequested.emit)
        for btn in (self.top16_btn, self.top32_btn, self.top64_btn):
            quick_row.addWidget(btn)
        layout.addLayout(quick_row)
        filters = QHBoxLayout()
        filters.addWidget(self.sorted_only_btn)
        filters.addWidget(self.reset_btn)
        layout.addLayout(filters)

        self.filter_hint_label = QLabel("选择数据源后连接，开始采集后可校准分选")
        self.filter_hint_label.setWordWrap(True)
        self.filter_hint_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(self.filter_hint_label)

    def _rebuild_grid_axes(self) -> None:
        self._plot.vb.setRange(
            xRange=(0.0, float(self._cols)),
            yRange=(0.0, float(self._rows)),
            padding=0.02,
            disableAutoRange=True,
        )
        self._last_active_tuple = ()
        self._last_max_rate = 10.0

        for line in self._port_sep_lines:
            self._plot.removeItem(line)
        self._port_sep_lines.clear()

        if self._num_channels > 128 and 128 % self._cols == 0:
            rows_per_port = 128 // self._cols
            n_ports = max(1, (self._num_channels + 127) // 128)
            y_ticks = [
                (rows_per_port * 0.5 + i * rows_per_port, f"Port {chr(65 + i)}")
                for i in range(n_ports)
            ]
            for row_sep in range(rows_per_port, self._rows, rows_per_port):
                sep = pg.InfiniteLine(
                    pos=row_sep,
                    angle=0,
                    pen=pg.mkPen("#3B475A", width=1, style=Qt.PenStyle.DashLine),
                )
                self._plot.addItem(sep)
                self._port_sep_lines.append(sep)
            port_range = f"Port A–{chr(65 + n_ports - 1)} / "
        else:
            y_ticks = [(r + 0.5, f"Ch {r * self._cols}") for r in range(self._rows)]
            port_range = ""

        step = max(1, self._cols // 4)
        x_ticks = [(c, str(c)) for c in range(0, self._cols, step)]
        if (self._cols - 1) not in [c for c, _ in x_ticks]:
            x_ticks.append((self._cols - 1, str(self._cols - 1)))

        self._plot.getAxis("left").setTicks([y_ticks])
        self._plot.getAxis("bottom").setTicks([x_ticks])
        self._title_label.setText(
            f"{self._num_channels} 通道全局总览 ({port_range}{self._cols}×{self._rows})"
        )

        marker_size = 18 if self._cols <= 8 else (13 if self._cols <= 16 else 9)
        self._active_scatter.setSize(marker_size)
        self._image_item.setImage(
            np.zeros((self._rows, self._cols), dtype=np.float32), autoLevels=False
        )

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels = list(channels)
        self._num_channels = max(1, len(self._channels))
        self._cols, self._rows = compute_heatmap_grid_dims(self._num_channels)
        self._rebuild_grid_axes()
        self.search_input.setPlaceholderText(
            f"输入通道号或名称（0–{self._num_channels - 1}），如 0, 5, 17"
        )

    def set_grid_size(self, grid_size: int) -> None:
        self._grid_size = max(1, int(grid_size))

    def set_filter_hint(self, text: str, is_error: bool = False, is_warning: bool = False) -> None:
        if is_error:
            color = ACCENT_DANGER
        elif is_warning:
            color = ACCENT_WARNING
        else:
            color = TEXT_MUTED
        self.filter_hint_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.filter_hint_label.setText(text)

    def apply_search_query(self) -> None:
        query = self.search_input.text()
        try:
            selected, ignored = parse_channel_query_with_warnings(
                query,
                self._channels,
                max_select=self._grid_size,
            )
        except ValueError as exc:
            self.set_filter_hint(str(exc), is_error=True)
            return

        preview = f"{selected[:8]}{'...' if len(selected) > 8 else ''}"
        if ignored:
            max_ch = max(0, self._num_channels - 1)
            self.set_filter_hint(
                f"已筛选 {len(selected)} 通道：{preview}（已忽略越界：{', '.join(ignored)}，"
                f"当前范围 0–{max_ch}）",
                is_warning=True,
            )
        else:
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
        if abs(max_rate - self._last_max_rate) > 1e-3:
            self._image_item.setLevels([0.0, max_rate])
            self._last_max_rate = max_rate

        active_tuple = tuple(self._active_channels)
        if active_tuple != self._last_active_tuple:
            self._last_active_tuple = active_tuple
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
        if ch in selected:
            self.channelClicked.emit(ch)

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
