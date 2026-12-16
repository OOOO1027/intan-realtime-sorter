"""Reusable plot styles and same-unit temporal diagnostics."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPen

from ..sorting.quality import _acg, compute_combined_isi_stats
from .theme import (
    ACCENT_PRIMARY,
    ACCENT_WARNING,
    BG_PLOT,
    DASHES,
    EDGE,
    TEXT_MUTED,
    slot,
    unit_color,
    unit_symbol,
)


def number(value: float | None, factor: float = 1, digits: int = 1) -> str:
    """Render finite measurements without inventing missing zeros."""
    return f"{value * factor:.{digits}f}" if value is not None and np.isfinite(value) else "—"


def plot(
    title: str = "", bottom: str = "", left: str = "", *, features: bool = False
) -> pg.PlotWidget:
    """Build a compact trace with shared canvas and readable axes."""
    p = pg.PlotWidget(background=BG_PLOT)
    p.hideButtons()
    p.setMenuEnabled(False)
    p.setMouseEnabled(x=False, y=False)
    if title:
        p.setTitle(title, color=TEXT_MUTED, size="12px")
    _axes(p, bottom, left, features)
    if left or bottom or features:
        p.showGrid(x=True, y=True, alpha=0.16)
    if features:
        for angle in (0, 90):
            p.addItem(pg.InfiniteLine(angle=angle, pen=EDGE), ignoreBounds=True)
    return p


def _axes(p: pg.PlotWidget, bottom: str, left: str, features: bool = False) -> None:
    font = QFont()
    font.setPixelSize(11)
    for side, label in (("left", left), ("bottom", bottom)):
        axis = p.getAxis(side)
        axis.setStyle(tickFont=font)
        axis.setTextPen(TEXT_MUTED)
        axis.setPen(EDGE)
        if label:
            axis.setLabel(label, color=TEXT_MUTED, **{"font-size": "11px"})
        if not label and not features:
            p.hideAxis(side)


def unit_pen(uid: int) -> QPen:
    """Encode the template with a second, non-color cue."""
    pen = pg.mkPen(unit_color(uid), width=2)
    pattern = DASHES[slot(uid)]
    if pattern:
        pen.setDashPattern(pattern)
    return pen


def scatter_points(item: pg.ScatterPlotItem, groups: dict, selected: int | None = None) -> None:
    """Group feature coordinates and emphasize the selected unit."""
    points = []
    for uid, coords in groups.items():
        active = selected in (None, uid)
        brush = pg.mkBrush(unit_color(uid) if active else (148, 163, 184, 60))
        points.extend(
            dict(pos=xy, symbol=unit_symbol(uid), brush=brush, size=8 if active else 5)
            for xy in coords[-400:]
        )
    item.setData(spots=points, pen=None)


class Spectrum(pg.PlotWidget):
    """Voltage or 1 ms event-rate Welch spectrum."""

    def __init__(self, title: str, rhythm: bool = False) -> None:
        super().__init__(background=BG_PLOT)
        self.title = title
        self.rhythm = rhythm
        self.hideButtons()
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        _axes(self, "Hz", "dB")
        self.showGrid(x=True, y=True, alpha=0.15)
        self.limit = 250 if rhythm else 3000
        self.setXRange(0, self.limit, padding=0)
        self.line = self.plot(pen=ACCENT_PRIMARY)
        self.marks = self.plot(pen=None, symbol="t", symbolBrush=ACCENT_WARNING, symbolSize=7)
        if not rhythm:
            for f in range(350, 1751, 100):
                self.addItem(
                    pg.InfiniteLine(pos=f, pen=pg.mkPen(EDGE, style=Qt.DashLine)), ignoreBounds=True
                )
        self.display({})

    def display(self, data: dict, sigma: float | None = None) -> None:
        """Draw only bins in range and label measured peaks."""
        d = data.get("rhythm" if self.rhythm else "voltage")
        suffix = "样本积累中"
        self.marks.clear()
        if d and len(d["db"]) and (not self.rhythm or data["ready"]):
            f = d["frequency_hz"]
            n = np.searchsorted(f, self.limit, side="right")
            self.line.setData(f[:n], d["db"][:n])
            suffix = ""
            if not self.rhythm:
                suffix = f"谐波 {number(d['harmonic_fraction'], 100)}%"
                if sigma is not None:
                    suffix += f" · σ {number(sigma)} µV"
                freq = data.get("detected", [])
                self.marks.setData(freq, np.interp(freq, f, d["db"]))
        else:
            self.line.clear()
        self.setTitle(self.title + "　" + suffix, size="12px", color=TEXT_MUTED)


class IntervalPlot(pg.PlotWidget):
    """Same-unit ISI and autocorrelation histograms."""

    def __init__(self) -> None:
        super().__init__(background=BG_PLOT)
        self.hideButtons()
        self.setMenuEnabled(False)
        self.zone = pg.LinearRegionItem(
            [0, 2], movable=False, brush=(255, 206, 103, 60), pen=ACCENT_WARNING
        )
        self.addItem(self.zone, ignoreBounds=True)
        self.bars = pg.BarGraphItem(x=[0], height=[0], width=0.92, brush=ACCENT_PRIMARY, pen=None)
        self.addItem(self.bars)
        _axes(self, "ms", "", True)

    def display(self, groups: dict, fs: float, acg: bool) -> str:
        """Pool only within-group counts, even in the all-units view."""
        stats = compute_combined_isi_stats(groups, fs)
        edges = np.arange(-50 if acg else 0, 51)
        counts = np.zeros(len(edges) - 1)
        for ts in groups.values():
            t = np.sort(ts)
            counts += _acg(t, fs)[1] if acg else np.histogram(np.diff(t) * 1000 / fs, edges)[0]
        self.zone.setVisible(not acg)
        self.setXRange(edges[0], 50, padding=0)
        self.bars.setOpts(x=edges[:-1] + 0.5, height=counts)
        return (
            number(stats.isi_violation_rate, 100, 2) + "%" if stats.isi_valid_pairs else "样本不足"
        )
