"""Array events and locally assigned spikes on linked sample clocks."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.ScatterPlotItem import renderSymbol
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QCheckBox, QComboBox, QFrame, QHBoxLayout, QVBoxLayout

from .overview_panel import mark_gaps
from .plots import Spectrum, plot
from .state import PopulationDensity, UIStateStore
from .theme import ACCENT_PRIMARY, CIVIDIS_LUT_32, slot, status_color, unit_color, unit_symbol


@lru_cache(maxsize=9)
def _marker(uid: int) -> tuple[np.ndarray, np.ndarray, int]:
    # 使用与稀疏散点相同的符号。图像行号随通道号向上增大。
    color = pg.mkColor(unit_color(uid))
    icon = renderSymbol(unit_symbol(uid), 6, pg.mkPen(None), pg.mkBrush(color))
    dy, dx = np.nonzero(pg.imageToArray(icon, transpose=False)[::-1, :, 3] >= 64)
    rgba = np.array(color.getRgb(), np.uint8).view(np.uint32)[0]
    return dy, dx, int(rgba)


def prepare_population(
    state: UIStateStore, local: bool, seconds: int, pixels: int, include_u0: bool
) -> tuple:
    """Build the dense display off the GUI thread, keeping raw rate counts."""
    result = state.population_events(local, seconds, pixels)
    events, start, end, _, gaps = result
    if not local or len(events) <= 2000:
        return result
    if not include_u0:
        events = events[events[:, 2] != 0]
    if len(events) <= 2000:
        return events, *result[1:]
    t, ch, uid = events.T
    base = int(uid.max()) + 1
    pairs, row = np.unique(ch.astype(int) * base + uid.astype(int), return_inverse=True)
    labels = [f"{key // base} U{key % base}" for key in pairs]
    end = max(start + 0.01, end)
    col = np.clip(((t - start) * (pixels / (end - start))).astype(int), 0, pixels - 1)
    # 同一行的同一像素只画一次，不为每个事件创建 Qt 对象。
    occupied = np.zeros((len(pairs), pixels), bool)
    occupied[row, col] = True
    image = np.zeros((len(pairs) * 8, pixels + 8), np.uint32)
    slots = np.array([slot(int(key % base)) for key in pairs])
    for u in np.unique(slots):
        rows = np.flatnonzero(slots == u)
        y, x = np.nonzero(occupied[rows])
        dy, dx, color = _marker(int(u))
        image[rows[y, None] * 8 + dy, x[:, None] + dx] = color
    rgba = image[:, 4:-4].copy().view(np.uint8).reshape(-1, pixels, 4)
    counts, _ = np.histogram(t, bins=max(1, round((end - start) / 0.05)), range=(start, end))
    return PopulationDensity(rgba, counts, labels), start, end, len(labels), gaps


class PopulationPanel(QFrame):
    """Raster, population rate, array spectrum and diagnostic rankings."""

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["全阵列 RHX 5002 事件", "观察组本地分选单元"])
        self.window_combo = QComboBox()
        for n in (5, 10, 30):
            self.window_combo.addItem(f"{n} s", n)
        self.u0 = QCheckBox("显示 U0")
        self.u0.setChecked(True)
        self.rank_combo = QComboBox()
        self.rank_combo.addItems(["底噪 σ (µV)", "2 ms 占窗率 (%)"])
        for w in (self.mode_combo, self.window_combo, self.u0):
            bar.addWidget(w)
        bar.addStretch()
        bar.addWidget(self.rank_combo)
        root.addLayout(bar)
        self.raster = plot("群体发放", "", "通道")
        self.raster.getAxis("left").enableAutoSIPrefix(False)
        self.rate = plot("", "样点时间 (s)", "群体总率 (次/s)")
        self.rate.setXLink(self.raster)
        self.rate_line = self.rate.plot(pen=ACCENT_PRIMARY, connect="finite")
        self.points = {}
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setLookupTable(CIVIDIS_LUT_32)
        self.raster.addItem(self.image)
        self.image.hide()
        root.addWidget(self.raster, 4)
        root.addWidget(self.rate, 2)
        lower = QHBoxLayout()
        self.voltage = Spectrum("观测道中位电压 PSD")
        self.rank = plot("通道排行", "", "µV")
        self.rank.showAxis("bottom")
        self.bars = pg.BarGraphItem(x=[0], height=[0], width=0.8, pen=None)
        self.rank.addItem(self.bars)
        lower.addWidget(self.voltage, 1)
        lower.addWidget(self.rank, 1)
        root.addLayout(lower, 4)
        self.channels = []
        self.rank_combo.currentIndexChanged.connect(self._rank)

    def display_statistics(self, data: dict) -> None:
        """Use only channels with a measured value."""
        self.channels = data["channels"]
        self._rank()

    def _rank(self) -> None:
        occ = self.rank_combo.currentIndex()
        rows = [(c.occupancy_2ms if occ else c.noise_sigma_uv, c) for c in self.channels]
        rows = sorted(
            [(v, c) for v, c in rows if v is not None and np.isfinite(v)], key=lambda item: -item[0]
        )[:12]
        self.rank.setLabel("left", "%" if occ else "µV")
        if not rows:
            self.bars.hide()
            self.rank.getAxis("bottom").setTicks([])
            self.rank.setTitle("通道排行 · 样本积累中", size="12px")
            return
        self.bars.show()
        self.rank.getAxis("bottom").setTicks(
            [
                [
                    (
                        i,
                        (
                            ("" if c.health in ("normal", "untested") else "✕")
                            + str(c.channel_index)
                        ),
                    )
                    for i, (_, c) in enumerate(rows)
                ]
            ]
        )
        self.bars.setOpts(
            x=np.arange(len(rows)),
            height=[v * (100 if occ else 1) for v, _ in rows],
            brushes=[
                ACCENT_PRIMARY if c.health in ("normal", "untested") else status_color("bad")
                for _, c in rows
            ],
        )
        self.rank.setTitle(
            "通道排行 · " + self.rank_combo.currentText() + " · ✕ 紫色坏道", size="12px"
        )

    def display(self, result: tuple) -> None:
        """Draw all events, switching dense source rasters to count images."""
        events, start, end, n, gaps = result
        local = bool(self.mode_combo.currentIndex())
        if local and not isinstance(events, PopulationDensity) and not self.u0.isChecked():
            events = events[events[:, 2] != 0]
        density = isinstance(events, PopulationDensity)
        if density:
            total = int(events.counts.sum())
        else:
            t, ch, uid = events.T
            total = len(t)
        self.u0.setEnabled(local)
        end = max(start + 0.01, end)
        self.raster.setXRange(start, end, padding=0)
        axis = self.raster.getAxis("left")
        if local:
            if density:
                labels = events.labels
            else:
                base = int(uid.max(initial=0)) + 1
                keys = ch.astype(int) * base + uid.astype(int)
                pairs, ch = np.unique(keys, return_inverse=True)
                labels = [f"{key // base} U{key % base}" for key in pairs]
                n = max(1, len(labels))
            stride = max(1, (n + 9) // 10)
            ticks = [(i, labels[i]) for i in range(0, len(labels), stride)]
            axis.setTicks([ticks])
        else:
            axis.setTicks(None)
        self.raster.setYRange(-0.5, n - 0.5, padding=0)
        dense = density or (not local and total > 12000)
        binned = local and (density or total > 12000)
        self.image.setVisible(dense)
        for p in self.points.values():
            p.hide()
        if dense:
            if density:
                image = events.image
            else:
                height = min(n, 360)
                col = np.clip(((t - start) * (1100 / (end - start))).astype(int), 0, 1099)
                row = (ch * height / n).astype(int)
                image = np.bincount(row * 1100 + col, minlength=height * 1100).reshape(height, 1100)
            self.image.setLookupTable(None if local else CIVIDIS_LUT_32)
            levels = None if local else (0, max(1, image.max()))
            self.image.setImage(image, autoLevels=False, levels=levels)
            self.image.setRect(QRectF(start, -0.5, end - start, n))
        else:
            times = t
            if binned:
                pixels = max(1, int(self.raster.getViewBox().width()))
                col = np.clip(((t - start) * (pixels / (end - start))).astype(int), 0, pixels - 1)
                # ch 已按通道与单元编号分行。只合并画面重叠点，计数仍保留全部事件。
                keep = np.unique(ch * pixels + col, return_index=True)[1]
                times, ch, uid = t[keep], ch[keep], uid[keep]
            for u in np.unique(uid).astype(int) if local else [-1]:
                if u not in self.points:
                    p = pg.ScatterPlotItem(
                        symbol=unit_symbol(u) if local else "s",
                        brush=unit_color(u) if local else ACCENT_PRIMARY,
                        size=7 if local else 3,
                        pen=None,
                    )
                    self.points[u] = p
                    self.raster.addItem(p)
                mask = uid == u if local else slice(None)
                self.points[u].setData(times[mask], ch[mask])
                self.points[u].show()
        suffix = " · 像素分箱" if binned else " · 密度" if dense else ""
        self.raster.setTitle(f"群体发放 · {total} 个事件" + suffix, size="12px")
        if density:
            counts = events.counts
            edges = np.linspace(start, end, len(counts) + 1)
        else:
            counts, edges = np.histogram(
                t, bins=max(1, round((end - start) / 0.05)), range=(start, end)
            )
        widths = np.diff(edges)
        for a, b in gaps:
            widths -= np.maximum(0, np.minimum(edges[1:], b) - np.maximum(edges[:-1], a))
        self.rate_line.setData(
            (edges[:-1] + edges[1:]) / 2, counts / np.where(widths > 1e-8, widths, np.nan)
        )
        for p in (self.rate, self.raster):
            mark_gaps(p, gaps)
