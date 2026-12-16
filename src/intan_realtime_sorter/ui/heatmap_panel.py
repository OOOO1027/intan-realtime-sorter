"""左侧多通道全局活跃度总览（32–1024 通道，每格一个通道并标注通道号）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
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
    ACCENT_WARNING,
    BG_INPUT,
    BORDER_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    rate_to_qcolor,
    status_color,
)


def compute_heatmap_grid_dims(num_channels: int) -> tuple[int, int]:
    """根据实际通道总数计算自适应总览网格的 (列数, 行数)。"""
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


class _Scale(QWidget):
    def paintEvent(self, event) -> None:
        """Paint the same discrete ramp used by the channel cells."""
        painter = QPainter(self)
        for i in range(32):
            a = i * self.width() // 32
            painter.fillRect(
                a, 0, (i + 1) * self.width() // 32 - a, self.height(), rate_to_qcolor(i, 31)
            )


class _ChannelBlockCanvas(QWidget):
    channelClicked = Signal(int, bool)
    channelHovered = Signal(int)
    activated = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.ids = []
        self.values = {}
        self.bad = set()
        self.bad_brush = QBrush(QColor(status_color("bad")), Qt.BDiagPattern)
        self.active = set()
        self.ports = {}
        self.maximum = 1.0
        self.focus = -1
        self.hover = -1
        self.setMinimumHeight(190)

    def configure_grid(self, num_channels: int, cols: int, rows: int) -> None:
        """Resize the grid without imposing a width limit."""
        self._num_channels = num_channels
        self._cols, self._rows = cols, rows
        self.update()

    def _cell(self) -> tuple[float, float]:
        return (self.width() - 24) / self._cols, self.height() / self._rows

    def paintEvent(self, event) -> None:
        """Draw port boundaries and independent subscription and bad-channel cues."""
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG_INPUT))
        if not self.ids:
            return
        w, h = self._cell()
        font = QFont()
        font.setPixelSize(12)
        p.setFont(font)
        for i, ch in enumerate(self.ids):
            x, y = 24 + i % self._cols * w, i // self._cols * h
            rect = QRectF(x + 1, y + 1, w - 2, h - 2)
            v = self.values.get(ch)
            color = rate_to_qcolor(v, self.maximum) if v is not None else QColor(BORDER_COLOR)
            p.fillRect(rect, color)
            if ch in self.bad:
                p.fillRect(rect, self.bad_brush)
            if w >= 33 and h >= 17:
                p.setPen(QColor(BG_INPUT if color.lightness() > 140 else TEXT_PRIMARY))
                label = str(ch)
                if h > 36 and w > 46:
                    label += "\n" + (f"{v:.1f}" if v is not None else "—")
                p.drawText(rect, Qt.AlignCenter, label)
            if ch in self.active:
                p.fillRect(QRectF(x + 2, y + 2, 5, 4), QColor(TEXT_PRIMARY))
            if ch in (self.focus, self.hover):
                p.setPen(QPen(QColor(ACCENT_WARNING), 2))
                p.drawRect(rect)
            if i in self.ports:
                p.setPen(QColor(TEXT_MUTED))
                p.drawLine(0, int(y), self.width(), int(y))
                p.drawText(QRectF(0, y, 23, max(16, h)), Qt.AlignCenter, self.ports[i])

    def _at(self, event) -> int:
        pos = event.position()
        w, h = self._cell()
        if pos.x() < 24:
            return -1
        i = int(pos.y() / h) * self._cols + int((pos.x() - 24) / w)
        return self.ids[i] if 0 <= i < len(self.ids) else -1

    def mousePressEvent(self, event) -> None:
        """Locate a channel or explicitly adjust the observation set."""
        ch = self._at(event)
        if ch >= 0:
            self.focus = ch
            self.channelClicked.emit(ch, bool(event.modifiers() & Qt.ShiftModifier))
            self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        """Open Snaps at the pointed channel."""
        if self._at(event) >= 0:
            self.activated.emit(self._at(event))

    def mouseMoveEvent(self, event) -> None:
        """Show channel values on hover."""
        ch = self._at(event)
        if ch != self.hover:
            self.hover = ch
            self.channelHovered.emit(ch)
            self.update()

    def leaveEvent(self, event) -> None:
        """Remove transient hover feedback."""
        self.hover = -1
        self.channelHovered.emit(-1)
        self.update()


class HeatmapOverviewPanel(QFrame):
    """全局实时发放率总览（每格一个通道）与智能通道筛选栏。"""

    located = Signal(int)
    activated = Signal(int)
    channelsSelected = Signal(list)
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

        self.source_events = True
        self.summaries = []
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        self._title_label = QLabel("1024 通道总览（32×32）")
        self._title_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        self._summary_label = QLabel("激活: 16 通道")
        self._summary_label.setObjectName("MutedLabel")
        header_row.addWidget(self._title_label)
        header_row.addStretch(1)
        header_row.addWidget(self._summary_label)
        layout.addLayout(header_row)

        self.metric_combo = QComboBox()
        self.metric_combo.addItems(
            ["发放率 (Hz)", "软件组数", "合格 SUA", "底噪 σ (µV)", "谐波与坏道状态"]
        )
        self.port_combo = QComboBox()
        self.port_combo.addItem("全阵列", "")
        header_row.addWidget(self.metric_combo)
        header_row.addWidget(self.port_combo)
        shortcuts = QHBoxLayout()
        self.port_buttons = []
        for i in range(8):
            button = QPushButton()
            button.clicked.connect(lambda _, index=i + 1: self.port_combo.setCurrentIndex(index))
            self.port_buttons.append(button)
            shortcuts.addWidget(button)
        layout.addLayout(shortcuts)
        self._canvas = _ChannelBlockCanvas()
        self._canvas.activated.connect(self.activated)
        self.port_combo.currentIndexChanged.connect(self._port)
        self.metric_combo.currentIndexChanged.connect(self._fit)
        self._canvas.channelClicked.connect(self._on_channel_clicked)
        self._canvas.channelHovered.connect(self._on_channel_hovered)
        layout.addWidget(self._canvas, stretch=1)

        scale = QHBoxLayout()
        scale.addWidget(QLabel("0"))
        ramp = _Scale()
        ramp.setFixedHeight(13)
        scale.addWidget(ramp, 1)
        self.max_label = QLabel("1 Hz")
        self.lock = QCheckBox("锁量程")
        fit = QPushButton("重适配")
        fit.clicked.connect(self._fit)
        for w in (self.max_label, self.lock, fit):
            scale.addWidget(w)
        layout.addLayout(scale)
        self._hover_label = QLabel("灰格 未计算 · 斜纹 坏道 · 白角 观察中 · Shift+点击增减")
        self._hover_label.setObjectName("MutedLabel")
        layout.addWidget(self._hover_label)

        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("通道号/名称，如 0,5,17")
        self.search_input.returnPressed.connect(self.apply_search_query)
        self.apply_search_btn = QPushButton("筛选")
        self.apply_search_btn.setObjectName("PrimaryButton")
        self.apply_search_btn.clicked.connect(self.apply_search_query)
        search_row.addWidget(self.search_input, stretch=1)
        search_row.addWidget(self.apply_search_btn)
        layout.addLayout(search_row)

        quick_grid = QGridLayout()
        quick_grid.setSpacing(6)
        self.top16_btn = QPushButton("Top16")
        self.top16_btn.clicked.connect(lambda: self.topNRequested.emit(16))
        self.top32_btn = QPushButton("Top32")
        self.top32_btn.clicked.connect(lambda: self.topNRequested.emit(32))
        self.sorted_only_btn = QPushButton("已分选")
        self.sorted_only_btn.clicked.connect(self.sortedOnlyRequested.emit)
        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self.resetChannelsRequested.emit)
        quick_grid.addWidget(self.top16_btn, 0, 0)
        quick_grid.addWidget(self.top32_btn, 0, 1)
        quick_grid.addWidget(self.sorted_only_btn, 0, 2)
        quick_grid.addWidget(self.reset_btn, 0, 3)
        layout.addLayout(quick_grid)

        self.filter_hint_label = QLabel("当前：默认前 16 通道（0–15）")
        self.filter_hint_label.setWordWrap(True)
        self.filter_hint_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(self.filter_hint_label)

    # ------------------------------------------------------------------
    def _rebuild_grid_axes(self) -> None:
        self._canvas.configure_grid(self._num_channels, self._cols, self._rows)
        self._title_label.setText(f"{self._num_channels} 通道总览（{self._cols}×{self._rows}）")
        self._title_label.setToolTip("每格 1 个通道，格内数字为通道号")

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        """Bind the current acquisition channel names and ports."""
        self._channels = list(channels)
        self._num_channels = max(1, len(self._channels))
        self._cols, self._rows = compute_heatmap_grid_dims(self._num_channels)
        self.summaries = []
        self._last_rates = np.zeros(self._num_channels)
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItem("全阵列", "")
        for port in dict.fromkeys(c.port for c in channels if c.port):
            self.port_combo.addItem("Port " + port, port)
        for i, button in enumerate(self.port_buttons, 1):
            button.setVisible(self.port_combo.count() > 2 and i < self.port_combo.count())
            button.setText(self.port_combo.itemText(i))
        self.port_combo.blockSignals(False)
        self._rebuild_grid_axes()
        self._canvas.focus = -1
        self._port()
        self.search_input.setPlaceholderText(
            f"通道号/名称（0–{self._num_channels - 1}），如 0,5,17"
        )

    def set_grid_size(self, grid_size: int) -> None:
        """Set the observation limit used by search and selection."""
        self._grid_size = max(1, int(grid_size))

    def set_filter_hint(self, text: str, is_error: bool = False, is_warning: bool = False) -> None:
        """Present a persistent observation or validation message."""
        if is_error:
            color = ACCENT_DANGER
        elif is_warning:
            color = ACCENT_WARNING
        else:
            color = TEXT_MUTED
        self.filter_hint_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.filter_hint_label.setText(text)

    def apply_search_query(self) -> None:
        """Validate the channel search and emit a subscription request."""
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
        """Update the selected metric and subscription markers."""
        self._last_rates = rates_hz
        self._active_channels = [int(ch) for ch in active_channels]
        if unit_counts is not None:
            self._last_unit_counts = dict(unit_counts)
        self._canvas.active = set(self._active_channels)
        self._summary_label.setText(f"观察 {len(self._active_channels)}")
        self._render()

    def _port(self) -> None:
        port = self.port_combo.currentData()
        canvas = self._canvas
        canvas.ids = [c.channel_index for c in self._channels if not port or c.port == port]
        canvas.configure_grid(len(canvas.ids), *compute_heatmap_grid_dims(len(canvas.ids)))
        canvas.ports = {
            i: self._channels[ch].port
            for i, ch in enumerate(canvas.ids)
            if not i or self._channels[ch].port != self._channels[canvas.ids[i - 1]].port
        }
        self._render()

    def _fit(self) -> None:
        self._render(True)

    def _render(self, fit: bool = False) -> None:
        mode = self.metric_combo.currentIndex()
        canvas = self._canvas
        canvas.bad = {
            c.channel_index for c in self.summaries if c.health not in ("normal", "untested")
        }
        values = {}
        for c in self.summaries:
            ch = c.channel_index
            if mode == 0:
                if c.rhx_rate_hz is not None and self.source_events:
                    values[ch] = float(self._last_rates[ch])
                elif c.local_rate_hz is not None:
                    values[ch] = c.local_rate_hz
            elif c.effective_samples or mode >= 3:
                v = (
                    None,
                    c.software_groups,
                    c.sua_count,
                    c.noise_sigma_uv,
                    None if c.harmonic_fraction is None else c.harmonic_fraction * 100,
                )[mode]
                if v is not None and np.isfinite(v):
                    values[ch] = v
        canvas.values = values
        if fit or not self.lock.isChecked():
            canvas.maximum = max(1.0, max((values.get(ch, 0.0) for ch in canvas.ids), default=0))
        unit = ("Hz", "组", "SUA", "µV", "%")[mode]
        self.max_label.setText(f"{canvas.maximum:.1f} {unit}")
        canvas.update()

    def _on_channel_clicked(self, channel: int, shift: bool) -> None:
        self.located.emit(channel)
        if not shift:
            return
        selected = list(self._active_channels)
        if channel in selected:
            if len(selected) > 1:
                selected.remove(channel)
        else:
            selected.append(channel)
        self.channelsSelected.emit(selected[-self._grid_size :])

    def _on_channel_hovered(self, channel: int) -> None:
        if channel < 0:
            self._hover_label.setText("灰格 未计算 · 斜纹 坏道 · 白角 观察中 · Shift+点击增减")
            return
        v = self._canvas.values.get(channel)
        text = f"{v:.2f}" if v is not None else "未计算"
        if channel in self._canvas.bad:
            text += " · ✕ 坏道"
        self._hover_label.setText(
            f"Ch {channel} · {self._channels[channel].native_name}　"
            f"{self.metric_combo.currentText()} {text}"
        )


HeatmapPanel = HeatmapOverviewPanel
