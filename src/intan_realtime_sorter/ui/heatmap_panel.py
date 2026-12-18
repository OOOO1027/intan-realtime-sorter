"""左侧多通道全局活跃度总览（32–1024 通道，每格一个通道并标注通道号）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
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
    ACCENT_PRIMARY,
    ACCENT_WARNING,
    BG_INPUT,
    BORDER_COLOR,
    TEXT_MUTED,
    build_heatmap_lut,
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


class _ChannelBlockCanvas(QWidget):
    """每格一个通道的活跃度方块：颜色表示发放率，格内标注通道号与单元数。"""

    channelClicked = Signal(int, bool)
    channelHovered = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(220)
        self._cols, self._rows = 8, 4
        self._num_channels = 32
        self._rates = np.zeros(32, dtype=np.float32)
        self._active: set[int] = set()
        self._unit_counts: dict[int, int] = {}
        self._lut = build_heatmap_lut()
        self._hover = -1
        self._max_rate = 10.0
        self.excluded: set[int] = set()

    def configure_grid(self, num_channels: int, cols: int, rows: int) -> None:
        self._num_channels = max(1, int(num_channels))
        self._cols = max(1, int(cols))
        self._rows = max(1, int(rows))
        self.update()

    def set_data(
        self,
        rates: np.ndarray,
        active: Sequence[int],
        unit_counts: Mapping[int, int] | None,
    ) -> None:
        self._rates = np.asarray(rates, dtype=np.float32)
        self._active = {int(ch) for ch in active}
        if unit_counts is not None:
            self._unit_counts = {int(k): int(v) for k, v in unit_counts.items()}
        self._max_rate = float(np.fmax.reduce(self._rates, initial=10.0))
        self.update()

    def set_hover(self, channel: int) -> None:
        if channel != self._hover:
            self._hover = int(channel)
            self.update()

    def _cell_rect(self, channel: int) -> QRectF:
        col = channel % self._cols
        row = channel // self._cols
        w = self.width() / self._cols
        h = self.height() / self._rows
        return QRectF(col * w + 1.5, row * h + 1.5, max(1.0, w - 3.0), max(1.0, h - 3.0))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QColor(BG_INPUT))

        w = self.width() / self._cols
        h = self.height() / self._rows
        draw_numbers = self._cols <= 16 and w >= 22.0 and h >= 18.0
        draw_badges = self._cols <= 16 and w >= 28.0 and h >= 22.0
        number_font = QFont("Consolas", max(8, min(14, int(min(w, h) * 0.34))))
        badge_font = QFont("Consolas", max(7, min(11, int(min(w, h) * 0.22))))

        for ch in range(self._num_channels):
            rect = self._cell_rect(ch)
            rate = float(self._rates[ch]) if ch < self._rates.size else 0.0
            ratio = min(1.0, max(0.0, rate / max(self._max_rate, 1e-6)))
            color = self._lut[int(ratio * 255.0)]
            fill = QColor(int(color[0]), int(color[1]), int(color[2]))
            brightness = 0.299 * fill.red() + 0.587 * fill.green() + 0.114 * fill.blue()

            painter.fillRect(rect, fill)
            if ch in self._active:
                painter.setPen(QPen(QColor(ACCENT_PRIMARY), 2.0))
            elif ch == self._hover:
                painter.setPen(QPen(QColor("#333333"), 1.4))
            else:
                painter.setPen(QPen(QColor(BORDER_COLOR), 1.0))
            painter.drawRect(rect)

            if draw_numbers:
                painter.setFont(number_font)
                painter.setPen(QColor("#1A1A1A") if brightness > 140 else QColor("#FFFFFF"))
                number = str(ch)
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(number)
                painter.drawText(
                    int(rect.center().x() - tw / 2),
                    int(rect.center().y() + fm.ascent() / 2 - 1),
                    number,
                )

            units = self._unit_counts.get(ch, 0)
            if (units > 0 or ch in self.excluded) and draw_badges:
                painter.setFont(badge_font)
                painter.setPen(QColor("#1A1A1A") if brightness > 140 else QColor("#FFFFFF"))
                badge = "×" if ch in self.excluded else f"U{units}"
                bw = painter.fontMetrics().horizontalAdvance(badge)
                painter.drawText(
                    int(rect.right() - bw - 3),
                    int(rect.bottom() - 3),
                    badge,
                )

        painter.end()

    def _channel_at(self, pos) -> int | None:
        fw = self.width() / self._cols
        fh = self.height() / self._rows
        col = int(pos.x() // fw)
        row = int(pos.y() // fh)
        if col < 0 or col >= self._cols or row < 0 or row >= self._rows:
            return None
        ch = row * self._cols + col
        return ch if 0 <= ch < self._num_channels else None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        ch = self._channel_at(event.position())
        if ch is None:
            return
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.channelClicked.emit(ch, shift)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        ch = self._channel_at(event.position())
        if ch is not None:
            self.channelHovered.emit(ch)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.channelHovered.emit(-1)


class HeatmapOverviewPanel(QFrame):
    """全局实时发放率总览（每格一个通道）与智能通道筛选栏。"""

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

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        self._title_label = QLabel("1024 通道总览（32×32）")
        self._title_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        self._title_label.setWordWrap(True)
        self._summary_label = QLabel("激活: 16 通道")
        self._summary_label.setObjectName("MutedLabel")
        self._summary_label.setWordWrap(True)
        header_row.addWidget(self._title_label)
        header_row.addStretch(1)
        header_row.addWidget(self._summary_label)
        layout.addLayout(header_row)

        self._canvas = _ChannelBlockCanvas()
        self._canvas.channelClicked.connect(self._on_channel_clicked)
        self._canvas.channelHovered.connect(self._on_channel_hovered)
        layout.addWidget(self._canvas, stretch=1)

        self._hover_label = QLabel("悬停：—（点击方块切换通道，Shift+点击增减）")
        self._hover_label.setObjectName("MutedLabel")
        self._hover_label.setWordWrap(True)
        layout.addWidget(self._hover_label)

        self.rate_summary = QLabel()
        self.rate_summary.setWordWrap(True)
        self.rate_summary.setToolTip(
            "全部道包含解除屏蔽后的坏道候选。仅好道只计阻抗正常且无持续波形异常的通道。"
            "每列用本地检出峰数除以该列有效通道秒。× 表示不参加活跃榜。"
        )
        self.rate_summary.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        layout.addWidget(self.rate_summary)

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
        quick_grid.addWidget(self.sorted_only_btn, 1, 0)
        quick_grid.addWidget(self.reset_btn, 1, 1)
        layout.addLayout(quick_grid)

        self.filter_hint_label = QLabel("当前：默认前 16 通道（0–15）")
        self.filter_hint_label.setWordWrap(True)
        self.filter_hint_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(self.filter_hint_label)

    # ------------------------------------------------------------------
    def _rebuild_grid_axes(self) -> None:
        self._canvas.configure_grid(self._num_channels, self._cols, self._rows)
        self._title_label.setText(
            f"{self._num_channels} 通道总览（{self._cols}×{self._rows}）"
        )
        self._title_label.setToolTip("每格 1 个通道，格内数字为通道号")

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels = list(channels)
        self._num_channels = max(1, len(self._channels))
        self._cols, self._rows = compute_heatmap_grid_dims(self._num_channels)
        self._rebuild_grid_axes()
        self.search_input.setPlaceholderText(
            f"通道号/名称（0–{self._num_channels - 1}），如 0,5,17"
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
        excluded: set[int] | None = None,
    ) -> None:
        self._canvas.excluded = excluded or set()
        self._last_rates = rates_hz
        self._active_channels = [int(ch) for ch in active_channels]
        if unit_counts is not None:
            self._last_unit_counts = dict(unit_counts)
        self._canvas.set_data(rates_hz, self._active_channels, self._last_unit_counts)
        self._summary_label.setText(f"激活: {len(self._active_channels)} 通道")

    def _on_channel_clicked(self, channel: int, shift: bool) -> None:
        if shift:
            # Shift+点击：只选当前通道。
            selected = [channel]
        else:
            # 普通点击：在当前选择上增减；满 32 时自动替换最旧的一个。
            current = list(self._active_channels)
            if channel in current and len(current) > 1:
                current.remove(channel)
            elif channel not in current:
                current.append(channel)
                current = current[-self._grid_size :]
            selected = current

        if len(selected) == 1:
            hint = f"已选通道 {selected[0]}（Shift+点击可单选其他通道）"
        else:
            hint = (
                f"已选热图方块：{selected[0]}–{selected[-1]}"
                f"（共 {len(selected)} 通道）"
            )
        self.set_filter_hint(hint)
        self.channelsSelected.emit(selected)

    def _on_channel_hovered(self, channel: int) -> None:
        self._canvas.set_hover(channel)
        if channel < 0:
            self._hover_label.setText(
                "悬停通道：—（点击增减，Shift+点击单选，Top16/Top32 批量选择）"
            )
            return
        name = (
            self._channels[channel].native_name
            if 0 <= channel < len(self._channels)
            else f"Ch-{channel:03d}"
        )
        rate = float(self._last_rates[channel]) if 0 <= channel < self._last_rates.size else 0.0
        if channel in self._canvas.excluded:
            hint = "发放率未知 · " if not np.isfinite(rate) else ""
            self._hover_label.setText(f"{name} (Ch {channel}) · {hint}× 不参加活跃榜")
            return
        units = self._last_unit_counts.get(channel, 0)
        self._hover_label.setText(
            f"悬停：{name} (Ch {channel}) | 发放率 {rate:.1f} Hz | 单元 {units}"
        )

