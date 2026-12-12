"""大于 32 通道时，在一张画布中同屏绘制原始片段、单元波形和模板。"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .state import ChannelRenderSnapshot, UIStateStore
from .theme import (
    ACCENT_PRIMARY,
    BG_CARD,
    BG_DARK,
    BG_PLOT,
    BORDER_COLOR,
    RAW_SPIKE_RGBA,
    TEXT_MUTED,
    TEXT_PRIMARY,
    get_unit_color_hex,
)


@lru_cache(maxsize=16)
def _time_axis(length: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, length)


class CompactChannelCanvas(QWidget):
    """8 列自适应画布。所有点击和绘制共用同一组行列边界。"""

    clicked = Signal(int)
    doubleClicked = Signal(int)
    _cols = 8

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.hide()
        self._rows = 1
        self._channels: list[int] = []
        self._names: list[str] = []
        self._snapshots: dict[int, ChannelRenderSnapshot] = {}
        self._rates: dict[int, int] = {}
        self.selected = 0
        self.mode = "split"
        self.show_unsorted = False
        self.calibrated = False
        self.threshold_uv = -50.0
        self.y_scale: str | float = "auto"
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_channels(self, indices: Sequence[int], names: list[str]) -> None:
        self._channels = list(indices)
        self._names = names
        self._snapshots.clear()
        self._rates.clear()
        self._rows = max(1, (len(indices) + self._cols - 1) // self._cols)
        self.setMinimumSize(80 * self._cols, 32 * self._rows)
        self.update()

    def refresh(self, state: UIStateStore, rates_hz: np.ndarray) -> None:
        for index, ch in enumerate(self._channels):
            snap = self._snapshots.get(ch)
            rate = round(float(rates_hz[ch])) if 0 <= ch < rates_hz.size else 0
            if snap is None or snap.version != state.get_channel_version_and_unit_count(ch)[0]:
                self._snapshots[ch] = state.get_channel_snapshot(ch)
            elif self._rates.get(ch) == rate:
                continue
            self._rates[ch] = rate
            self.update(self.cell_rect(index))

    def cell_rect(self, index: int) -> QRect:
        row, col = divmod(index, self._cols)
        w, h = self.width(), self.height()
        x, y = w * col // self._cols, h * row // self._rows
        return QRect(x, y, w * (col + 1) // self._cols - x, h * (row + 1) // self._rows - y)

    def _channel_at(self, pos: QPoint) -> int | None:
        if not self.rect().contains(pos):
            return None
        col = ((pos.x() + 1) * self._cols - 1) // self.width()
        row = ((pos.y() + 1) * self._rows - 1) // self.height()
        index = row * self._cols + col
        return self._channels[index] if index < len(self._channels) else None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        ch = self._channel_at(event.position().toPoint())
        if ch is not None and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(ch)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        ch = self._channel_at(event.position().toPoint())
        if ch is not None and event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(ch)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.fillRect(event.rect(), QColor(BG_DARK))
            font = painter.font()
            font.setPixelSize(10)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            region = event.region()
            for index, ch in enumerate(self._channels):
                cell = self.cell_rect(index)
                if not region.intersects(cell):
                    continue
                selected = self.selected == ch
                area = cell.adjusted(1, 1, -2, -2)
                painter.fillRect(area, QColor(BG_PLOT))
                painter.setPen(QColor(ACCENT_PRIMARY if selected else BORDER_COLOR))
                painter.drawRect(area)
                header = area.adjusted(1, 1, -1, -1)
                header.setHeight(13)
                painter.fillRect(header, QColor("#134E6F" if selected else BG_CARD))
                snap = self._snapshots.get(ch)
                count = snap.unit_count if snap else 0
                rate = self._rates.get(ch, 0)
                summary = f"{rate} Hz   {count}U"
                if metrics.horizontalAdvance(self._names[index] + summary) + 10 > header.width():
                    summary = f"{count}U"
                flags = Qt.AlignmentFlag.AlignVCenter
                painter.setPen(QColor(ACCENT_PRIMARY if count else TEXT_MUTED))
                painter.drawText(header.adjusted(0, 0, -4, 0), flags | Qt.AlignRight, summary)
                available = header.width() - metrics.horizontalAdvance(summary) - 10
                name = metrics.elidedText(
                    self._names[index], Qt.TextElideMode.ElideRight, available
                )
                painter.setPen(QColor(TEXT_PRIMARY))
                painter.drawText(header.adjusted(4, 0, 0, 0), flags | Qt.AlignLeft, name)
                if snap:
                    self._draw_traces(painter, area.adjusted(3, 16, -3, -2), snap)
        finally:
            painter.end()

    def _draw_traces(self, p: QPainter, area: QRect, snap: ChannelRenderSnapshot) -> None:
        raw = snap.raw_waveforms[-4:]
        show_noise = self.show_unsorted and not (self.mode == "overlay" and not snap.unit_count)
        sorted_traces = [
            (uid, waves[-1])
            for uid, waves in snap.unit_waveforms.items()
            if waves and (uid > 0 or show_noise)
        ]
        lo, hi = -260.0, 140.0
        if isinstance(self.y_scale, (int, float)):
            bound = max(20.0, abs(float(self.y_scale)))
            lo, hi = -bound, bound
        elif self.y_scale == "auto":
            traces = [w for w in raw if w.size] if self.mode != "tdt" else []
            traces.extend(w for _, w in sorted_traces if w.size)
            traces.extend(t.mean_waveform_uv for t in snap.templates if t.mean_waveform_uv.size)
            lo = min(-75.0, 1.2 * self.threshold_uv)
            hi = 55.0
            if traces:
                lo = min(lo, min(float(w.min()) for w in traces) * 1.08)
                hi = max(hi, max(float(w.max()) for w in traces) * 1.08)

        split = self.mode == "split"
        width = (area.width() - 4) // 2 if split else area.width()
        scale = (area.height() - 1) / (hi - lo)
        p.save()
        p.setClipRect(area)
        p.translate(area.left(), area.top() + hi * scale)
        p.setPen(QPen(QColor("#94622A"), 1, Qt.PenStyle.DashLine))
        y = round(-self.threshold_uv * scale)
        p.drawLine(0, y, area.width(), y)
        p.scale(width - 1, -scale)

        def draw(wave: np.ndarray, color: QColor, weight: float = 1.0) -> None:
            pen = QPen(color, weight)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawPath(pg.arrayToQPath(_time_axis(wave.size), wave))

        if self.mode != "tdt":
            for wave in raw:
                draw(wave, QColor(*RAW_SPIKE_RGBA))
        if split:
            p.translate((width + 4) / (width - 1), 0)
        for uid, wave in sorted_traces:
            draw(wave, QColor(get_unit_color_hex(uid)))
        for tpl in snap.templates:
            draw(tpl.mean_waveform_uv, QColor(get_unit_color_hex(tpl.unit_id)), 1.7)
        p.restore()
        if split:
            p.setPen(QColor(BORDER_COLOR))
            p.drawLine(area.center().x(), area.top(), area.center().x(), area.bottom())
        if snap.unit_count == 0 and not self.show_unsorted and self.mode != "overlay":
            p.setPen(QColor(TEXT_MUTED))
            right = area.adjusted(width + 4 if split else 0, 0, 0, 0)
            p.drawText(right, Qt.AlignCenter, "无单元" if self.calibrated else "待校准")
