"""左侧多通道全局活跃度总览（32–1024 通道，每格一个通道并标注通道号）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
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
from .state import format_firing_rate, parse_channel_query_with_warnings
from .theme import (
    ACCENT_DANGER,
    ACCENT_PRIMARY,
    ACCENT_WARNING,
    BG_INPUT,
    BORDER_COLOR,
    TEXT_MUTED,
    build_heatmap_lut,
    cell_ink,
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


# 在浅色主题原有的 256 色里选取明度间隔接近的八档图例。
LEGEND_STEPS = (0, 30, 66, 102, 141, 183, 219, 255)


class _ChannelBlockCanvas(QWidget):
    """每格一个通道的活跃度方块：颜色表示发放率，格内标注通道号与单元数。"""

    channelClicked = Signal(int, bool)
    channelHovered = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(184)
        self._cols, self._rows = 8, 4
        self._num_channels = 32
        self._rates = np.zeros(32, dtype=np.float32)
        self._active: set[int] = set()
        self._unit_counts: dict[int, int] = {}
        self._cells = list(range(32))
        self._lut = [
            (QColor(*map(int, rgb)), QColor(cell_ink(rgb[:3]))) for rgb in build_heatmap_lut()
        ]
        self.statuses: dict[int, str] = {}
        self.bad_channels: set[int] = set()
        self._hover = -1
        self._max_rate = 10.0
        self.excluded: set[int] = set()

    def configure_grid(self, cells: list[int], cols: int, rows: int) -> None:
        """Map visible grid locations back to global indices."""
        self._cells = cells
        self._num_channels = len(cells)
        self._cols = max(1, int(cols))
        self._rows = max(1, int(rows))
        self.update()

    def set_data(
        self,
        rates: np.ndarray,
        active: Sequence[int],
        unit_counts: Mapping[int, int] | None,
    ) -> None:
        """Update values for the entire array while retaining the current port view."""
        self._rates = np.asarray(rates, dtype=np.float32)
        self._active = {int(ch) for ch in active}
        if unit_counts is not None:
            self._unit_counts = {int(k): int(v) for k, v in unit_counts.items()}
        valid = self._rates[np.isfinite(self._rates)]
        self._max_rate = max(1.0, float(valid.max()) if valid.size else 1.0)
        self.update()

    def set_hover(self, channel: int) -> None:
        if channel != self._hover:
            self._hover = int(channel)
            self.update()

    def _cell_rect(self, channel: int) -> QRectF:
        return self._rect_at(self._cells.index(channel))

    def _rect_at(self, index: int) -> QRectF:
        row, col = divmod(index, self._cols)
        w = self.width() / self._cols
        h = self.height() / self._rows
        return QRectF(col * w + 1.5, row * h + 1.5, max(1.0, w - 3.0), max(1.0, h - 3.0))

    def badge(self, channel: int) -> str:
        """Distinguish local observation states from positive unit counts."""
        status = self.statuses.get(channel)
        if status == "预热":
            return "预"
        mark = {"已屏蔽": "×", "未观察": "·", "无事件": "○", "已停止计算": "Ⅱ"}.get(status)
        units = self._unit_counts.get(channel, 0)
        return f"{mark or ''}{units} 组" if units else mark or ""

    def paintEvent(self, event) -> None:  # noqa: N802
        """Draw labels only when they fit, with a separate bad-channel hatch."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG_INPUT))
        w, h = self.width() / self._cols, self.height() / self._rows
        font = QFont(self.font())
        font.setPixelSize(max(9, min(14, int(w * 0.37), int(h * 0.39))))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        small = QFont(font)
        small.setPixelSize(11)
        small_metrics = QFontMetrics(small)
        hatch = QBrush(QColor("#8494A4"), Qt.BDiagPattern)
        frame = QPen(QColor(BORDER_COLOR))
        active = QPen(QColor(ACCENT_PRIMARY), 2)
        hover = QPen(QColor(ACCENT_PRIMARY), 2)
        for i, ch in enumerate(self._cells):
            rect = self._rect_at(i)
            rate = self._rates[ch] if ch < self._rates.size else np.nan
            if np.isfinite(rate):
                fill, ink = self._lut[round(max(0.0, rate) / self._max_rate * (len(self._lut) - 1))]
            else:
                fill, ink = QColor("#E3E3E3"), QColor("#000000")
            painter.fillRect(rect, fill)
            if ch in self.bad_channels:
                painter.fillRect(rect, hatch)
            painter.setPen(hover if ch == self._hover else active if ch in self._active else frame)
            painter.drawRect(rect)
            if ch in self._active:
                painter.setPen(ink)
                painter.drawRect(rect.adjusted(2, 2, -2, -2))
            badge = self.badge(ch)
            number = str(ch)
            fits = rect.width() >= metrics.horizontalAdvance(number) + 3 and rect.height() >= 15
            if fits:
                painter.setPen(ink)
                painter.setFont(font)
                both = (
                    badge and rect.height() >= 27
                    and rect.width() >= small_metrics.horizontalAdvance(badge) + 7
                )
                box = rect.adjusted(0, 0, 0, -12) if both else rect
                if ch in self.bad_channels:
                    text_rect = metrics.boundingRect(number).adjusted(-1, -1, 1, 1)
                    text_rect.moveCenter(box.center().toPoint())
                    painter.fillRect(text_rect, fill)
                painter.drawText(box, Qt.AlignCenter, number)
                if both:
                    painter.setFont(small)
                    box = rect.adjusted(3, rect.height() - 16, -4, -3)
                    if ch in self.bad_channels:
                        painter.fillRect(box, fill)
                    painter.drawText(box, Qt.AlignRight | Qt.AlignVCenter, badge)
                    continue
            # 放不下组数时仍画前面的状态符号。
            badge = badge[:1]
            if badge == "预":
                painter.setPen(ink)
                painter.setFont(small)
                painter.drawText(rect, Qt.AlignBottom | Qt.AlignRight, badge)
            elif badge in ("×", "·", "○", "Ⅱ"):
                # 小格也用几何标记，不依赖字体能否显示或人眼能否分辨色相。
                painter.setPen(QPen(ink, 1.2))
                r = min(3.0, rect.width() * 0.32, rect.height() * 0.32)
                c = rect.center() if not fits else rect.bottomRight() - QPointF(r + 1, r + 1)
                if badge in ("○", "·"):
                    if badge == "·":
                        painter.setBrush(ink)
                        r *= 0.26
                    painter.drawEllipse(c, r, r)
                    painter.setBrush(Qt.NoBrush)
                else:
                    for dx in (-r, r):
                        painter.drawLine(
                            c + QPointF(dx, -r), c + QPointF(-dx if badge == "×" else dx, r)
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
        return self._cells[ch] if 0 <= ch < self._num_channels else None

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
    snapsRequested = Signal(int)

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
        self._selected = 0

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        header_row = QHBoxLayout()
        self._title_label = QLabel("1024 通道总览（32×32）")
        self._title_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        self._summary_label = QLabel("激活: 16 通道")
        self._summary_label.setObjectName("MutedLabel")
        self._summary_label.setWordWrap(True)
        header_row.addWidget(self._title_label)
        header_row.addStretch(1)
        self.port_combo = QComboBox()
        self.port_combo.setToolTip("放大一个端口，不改变采集或观察列表")
        self.port_combo.currentIndexChanged.connect(self._rebuild_grid_axes)
        header_row.addWidget(self.port_combo)
        header_row.addWidget(self._summary_label)
        layout.addLayout(header_row)

        self.scale = QLabel()
        self.scale.setToolTip("Hz（赫兹）表示每秒的事件次数。双框是右侧行视图选中的道。")
        layout.addWidget(self.scale)
        self._canvas = _ChannelBlockCanvas()
        self._canvas.channelClicked.connect(self._on_channel_clicked)
        self._canvas.channelHovered.connect(self._on_channel_hovered)
        layout.addWidget(self._canvas, stretch=1)

        legend = QLabel("× 屏蔽  · 未观察  ○ 本地无峰  Ⅱ 停算  预 预热  斜纹 坏道  双框 已选")
        legend.setWordWrap(True)
        legend.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(legend)
        self._hover_label = QLabel()
        self._hover_label.setToolTip(
            "单击增减，Shift + 单击只选本道。移开鼠标后保留上次点击的通道。"
        )
        layout.addWidget(self._hover_label)
        self.rank_label = QLabel()
        self.rank_label.setToolTip("本段前五，以对应有效样点计时。每道下方是峰率和本地分组数。")
        layout.addWidget(self.rank_label)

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
        self.snaps_btn = QPushButton("在 Snaps 打开")
        self.snaps_btn.setToolTip("在独立的单通道查看器打开最近点击或搜索的通道")
        self.snaps_btn.clicked.connect(lambda: self.snapsRequested.emit(self._selected))
        search_row.addWidget(self.snaps_btn)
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
        self.top16_btn.setToolTip("按图上同一段发放率选择前 16 道，替换观察列表")
        self.top32_btn.setToolTip("按图上同一段发放率选择前 32 道，替换观察列表")
        quick_grid.addWidget(self.top16_btn, 0, 0)
        quick_grid.addWidget(self.top32_btn, 0, 1)
        quick_grid.addWidget(self.sorted_only_btn, 0, 2)
        quick_grid.addWidget(self.reset_btn, 0, 3)
        layout.addLayout(quick_grid)

        self.filter_hint_label = QLabel("当前：默认前 16 通道（0–15）")
        self.filter_hint_label.setWordWrap(True)
        self.filter_hint_label.setMinimumHeight(30)
        self.filter_hint_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(self.filter_hint_label)

    # ------------------------------------------------------------------
    def _rebuild_grid_axes(self) -> None:
        port = self.port_combo.currentData()
        ids = [c.channel_index for c in self._channels if not port or c.port == port]
        self._cols, self._rows = compute_heatmap_grid_dims(len(ids))
        if port and len(ids) > 64:
            self._cols = 12
            self._rows = (len(ids) + self._cols - 1) // self._cols
        self._canvas.configure_grid(ids, self._cols, self._rows)
        self._title_label.setText(
            f"端口 {port} · {len(ids)} 道"
            if port
            else f"{len(ids)} 通道总览（{self._cols}×{self._rows}）"
        )
        self._title_label.setToolTip("每格 1 个通道，格内数字为通道号")

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels = list(channels)
        self._num_channels = max(1, len(self._channels))
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItem("全阵列", None)
        for port in dict.fromkeys(c.port for c in channels):
            self.port_combo.addItem(f"端口 {port}", port)
        self.port_combo.blockSignals(False)
        self.port_combo.setVisible(self.port_combo.count() > 2)
        self._selected = 0
        self._canvas.set_hover(-1)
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

        if selected:
            self._selected = selected[0]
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
        statuses: dict[int, str] | None = None,
        bad_channels: set[int] | None = None,
        ranking: Sequence[int] = (),
        metric: str = "本地",
    ) -> None:
        """Render one rate source, the selection and all-channel ranking at one cutoff."""
        self._canvas.excluded = excluded or set()
        self._canvas.statuses = statuses or {}
        self._canvas.bad_channels = bad_channels or set()
        self._last_rates = rates_hz
        self._active_channels = [int(ch) for ch in active_channels]
        if unit_counts is not None:
            self._last_unit_counts = dict(unit_counts)
        self._canvas.set_data(rates_hz, self._active_channels, self._last_unit_counts)
        self._summary_label.setText(f"已选 {len(self._active_channels)} 道")
        colors = "".join(
            f'<span style="background:{c.name()}">&nbsp;&nbsp;&nbsp;&nbsp;</span>'
            for c, _ in (self._canvas._lut[i] for i in LEGEND_STEPS)
        )
        self.scale.setText(f"本段{metric}　0 {colors} {self._canvas._max_rate:.1f} Hz")
        rows = []
        for ch in ranking[:5]:
            if not 0 <= ch < min(len(self._channels), len(rates_hz)):
                continue
            count = self._count_text(ch)
            rows.append(
                f"<td align='center'><b>{self._channels[ch].native_name}</b>"
                f"<br>{rates_hz[ch]:.2f}<br>{count}</td>"
            )
        title = f"本段{metric}<br>前五 Hz<br>本地分组"
        self.rank_label.setText(
            f"<table width='100%'><tr><td>{title}</td>{''.join(rows)}</tr></table>"
            if rows
            else "本段暂无可排名的通道"
        )
        self._on_channel_hovered(self._canvas._hover)

    def _count_text(self, channel: int) -> str:
        status = self._canvas.statuses.get(channel)
        if status == "预热":
            return status
        if not self._last_unit_counts.get(channel) and status in ("已屏蔽", "未观察", "已停止计算"):
            return {"已屏蔽": "屏蔽", "未观察": "未算", "已停止计算": "停算"}[status]
        return f"{self._last_unit_counts.get(channel, 0)} 组"

    def _on_channel_clicked(self, channel: int, shift: bool) -> None:
        self._selected = channel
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
            hint = f"已选热图方块：{selected[0]}–{selected[-1]}（共 {len(selected)} 通道）"
        self.set_filter_hint(hint)
        self.channelsSelected.emit(selected)

    def _on_channel_hovered(self, channel: int) -> None:
        if not 0 <= channel < len(self._channels):
            channel = -1
        self._canvas.set_hover(channel)
        if not self._channels:
            return
        if channel < 0:
            channel = self._selected
        name = self._channels[channel].native_name
        rate = self._last_rates[channel] if channel < len(self._last_rates) else np.nan
        value = format_firing_rate(rate)
        status = self._canvas.statuses.get(channel, "等待数据")
        if status == "无事件":
            status = "本地无峰"
        self._hover_label.setText(
            f"{name}  ·  {value}  ·  {self._count_text(channel)}  ·  {status}"
            "  |  单击增减，Shift 单选"
        )

