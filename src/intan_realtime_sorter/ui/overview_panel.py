"""Global channel map, sample-clock trend and searchable quality table."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .heatmap_panel import HeatmapOverviewPanel
from .plots import plot
from .theme import ACCENT_PRIMARY, ACCENT_WARNING, EDGE, REFERENCE, status_color

HEALTH = {
    "normal": "✓ 正常",
    "untested": "? 未测",
    "open": "✕ 开路",
    "short": "✕ 短路",
    "abnormal_noise": "▲ 异常",
    "saturated": "✕ 饱和",
}


def mark_gaps(chart: pg.PlotWidget, gaps: list) -> None:
    """Show missing sample spans in seconds."""
    if getattr(chart, "gaps", None) == gaps:
        return
    chart.gaps = gaps
    for band in getattr(chart, "regions", []):
        chart.removeItem(band)
    chart.regions = []
    for a, b in gaps:
        band = pg.LinearRegionItem((a, b), movable=False, brush=(148, 163, 184, 75), pen=EDGE)
        chart.addItem(band, ignoreBounds=True)
        chart.regions.append(band)


class OverviewPanel(QFrame):
    """Link the array map to a stable, numerically sortable table."""

    activated = Signal(int)
    unitActivated = Signal(int, int)

    def __init__(self, heatmap: HeatmapOverviewPanel) -> None:
        super().__init__()
        self.heatmap = heatmap
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.addWidget(heatmap, 48)
        right = QVBoxLayout()
        root.addLayout(right, 52)
        self.trend = plot("本地发放率 · 虚线为新段", "样点时间 (s)", "单道均率 Hz")
        self.line = self.trend.plot(pen=pg.mkPen(ACCENT_PRIMARY, width=2), connect="finite")
        self.lines = []
        self.hist = plot("每道软件组数", "", "通道数")
        self.hist.showAxis("bottom")
        self.hist.getAxis("bottom").setTicks(
            [list(enumerate(["0", "1", "2", "3", "4+", "未分选"]))]
        )
        self.histogram_counts = [0] * 6
        self.bars = pg.BarGraphItem(
            x=np.arange(6),
            height=self.histogram_counts,
            width=0.66,
            brushes=[ACCENT_PRIMARY] * 5 + [REFERENCE],
            pen=None,
        )
        self.hist.addItem(self.bars)
        self.labels = [pg.TextItem(anchor=(0.5, 1)) for _ in range(6)]
        for label in self.labels:
            self.hist.addItem(label, ignoreBounds=True)
        right.addWidget(self.trend, 3)
        right.addWidget(self.hist, 3)
        bar = QHBoxLayout()
        self.scope = QComboBox()
        self.scope.addItems(["通道", "单元"])
        bar.addWidget(self.scope)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索通道号 / 原生名")
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["全部", "已分选", "有SUA", "坏道异常"])
        self.resume = QPushButton("恢复排序")
        self.resume.clicked.connect(self._resume)
        for w in (self.search, self.filter_combo, self.resume):
            bar.addWidget(w)
        right.addLayout(bar)
        labels = [
            "通道",
            "状态",
            "底噪σ",
            "RHX Hz",
            "本地 Hz",
            "软件组",
            "合格SUA",
            "2ms占窗%",
            "谐波%",
        ]
        self.headers = [
            labels,
            ["通道", "单元", "等级", "峰数", "Hz", "SNR", "FWHM µs", "ISI违例%", "占窗%"],
        ]
        self.table = t = QTableWidget(0, len(labels))
        t.setHorizontalHeaderLabels(labels)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        t.setSelectionMode(QTableWidget.SingleSelection)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        t.setAlternatingRowColors(True)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(25)
        h = t.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.Stretch)
        h.setSectionsClickable(True)
        h.setSortIndicatorShown(True)
        h.setSortIndicator(0, Qt.AscendingOrder)
        h.sectionClicked.connect(self._sort)
        t.cellDoubleClicked.connect(self._activate)
        right.addWidget(t, 5)
        self.channel_rows = {}
        self.unit_rows = {}
        self.scope.currentIndexChanged.connect(self._scope)
        self.order = []
        self.previous = {}
        self.column = 0
        self.reverse = False
        self.search.textChanged.connect(self._filter)
        self.filter_combo.currentIndexChanged.connect(self._filter)
        heatmap.located.connect(self.locate)
        heatmap.activated.connect(self.activated)

    def _activate(self, row: int, column: int) -> None:
        key = self.order[row]
        if self.scope.currentIndex():
            self.unitActivated.emit(*key)
        else:
            self.activated.emit(key)

    def _scope(self, index: int) -> None:
        self.table.setHorizontalHeaderLabels(self.headers[index])
        self.table.horizontalHeader().setSortIndicator(0, Qt.AscendingOrder)
        self.column = 0
        self.reverse = False
        self.previous.clear()
        self.table.setRowCount(0)
        self.order = []
        self._filter()

    def _sort(self, col: int) -> None:
        self.column = col
        self.reverse = self.table.horizontalHeader().sortIndicatorOrder() == Qt.DescendingOrder
        self._resume()

    def _resume(self) -> None:
        self.table.clearSelection()
        self._filter()

    def locate(self, ch: int) -> None:
        """Select and scroll to a channel even if previously filtered out."""
        self.scope.setCurrentIndex(0)
        if ch not in self.order:
            self.search.clear()
            self.filter_combo.setCurrentIndex(0)
        if ch in self.order:
            row = self.order.index(ch)
            self.table.selectRow(row)
            self.table.scrollToItem(self.table.item(row, 0))

    def _filter(self) -> None:
        mode = self.filter_combo.currentIndex()
        query = self.search.text().strip().lower()
        units = bool(self.scope.currentIndex())
        rows = self.unit_rows if units else self.channel_rows
        ids = []
        for key, v in rows.items():
            ch = key[0] if units else key
            channel = self.channel_rows[ch]
            if (
                query
                and query not in v[0].lower()
                and query != str(ch)
                and not (units and query in v[1].lower())
            ):
                continue
            if (
                True,
                bool(channel[5]),
                v[2] == "SUA" if units else bool(channel[6]),
                channel[1][0] in "✕▲",
            )[mode]:
                ids.append(key)
        if self.table.selectionModel().hasSelection():
            valid = set(ids)
            keep = set(self.order)
            ids = [i for i in self.order if i in valid] + [i for i in ids if i not in keep]
        else:
            col = self.column
            ids.sort(
                key=lambda ch: (
                    rows[ch][col]
                    if rows[ch][col] is not None
                    else (-np.inf if self.reverse else np.inf)
                ),
                reverse=self.reverse,
            )
        t = self.table
        if self.order != ids:
            t.clearSelection()
            self.order = ids
            t.setRowCount(len(ids))
        for i, ch in enumerate(ids):
            row = rows[ch]
            old = self.previous.get(i, ())
            if old == row:
                continue
            for j, value in enumerate(row):
                if old and old[j] == value:
                    continue
                item = t.item(i, j)
                if item is None:
                    item = QTableWidgetItem()
                    t.setItem(i, j, item)
                item.setText("—" if value is None else str(value))
                if not units and j == 1:
                    key = {"✓": "normal", "▲": "warning", "✕": "bad", "?": "unknown"}[value[0]]
                    item.setBackground(QColor("#44" + status_color(key)[1:]))
            self.previous[i] = row
        if len(self.previous) > len(ids):
            self.previous = {i: self.previous[i] for i in range(len(ids))}

    def display(self, data: dict) -> None:
        """Update all panes from one immutable statistics result."""
        self.heatmap.summaries = data["channels"]
        fs = data["summary"]["sample_rate_hz"]
        xs, ys, gaps, changes = [], [], [], []
        prev = None
        for point in data["history"]:
            start = point["start_sample"] / fs
            if prev and prev["epoch_id"] != point["epoch_id"]:
                changes.append(start)
            if prev and (prev["gap_after"] or prev["end_sample"] != point["start_sample"]):
                if prev["end_sample"] < point["start_sample"]:
                    gaps.append((prev["end_sample"] / fs, start))
                xs.append(np.nan)
                ys.append(np.nan)
            xs.extend([start, point["end_sample"] / fs])
            rate = point["mean_channel_rate_hz"]
            ys.extend([rate if rate is not None else np.nan] * 2)
            prev = point
        self.line.setData(xs, ys)
        mark_gaps(self.trend, gaps)
        if changes != [marker.value() for marker in self.lines]:
            for marker in self.lines:
                self.trend.removeItem(marker)
            self.lines = [
                pg.InfiniteLine(x, pen=pg.mkPen(ACCENT_WARNING, style=Qt.DashLine)) for x in changes
            ]
            for marker in self.lines:
                self.trend.addItem(marker, ignoreBounds=True)
        h = data["histogram"]
        self.histogram_counts = [h.get(i, 0) for i in range(4)] + [
            sum(v for k, v in h.items() if k >= 4),
            len(data["channels"]) - sum(h.values()),
        ]
        self.bars.setOpts(height=self.histogram_counts)
        for i, (label, value) in enumerate(zip(self.labels, self.histogram_counts)):
            label.setText(str(value))
            label.setPos(i, value)
        self.hist.setYRange(0, max(1, max(self.histogram_counts)) * 1.3, padding=0.05)

        def val(x: float | None, k: int = 1) -> float | None:
            """Round an available value for numeric table sorting."""
            return round(x * k, 2) if x is not None and np.isfinite(x) else None

        self.unit_rows = {
            (u.channel_index, u.unit_id): (
                data["channels"][u.channel_index].native_name,
                f"U{u.unit_id}",
                u.metrics.grade_code,
                u.metrics.n_spikes,
                val(u.metrics.firing_rate_hz),
                val(u.metrics.ptp_snr),
                val(u.metrics.fwhm_us),
                val(u.metrics.isi_violation_rate, 100),
                val(data["unit_occupancy"].get((u.channel_index, u.unit_id)), 100),
            )
            for u in data["units"]
        }
        self.channel_rows = {
            c.channel_index: (
                c.native_name,
                HEALTH[c.health],
                val(c.noise_sigma_uv),
                val(c.rhx_rate_hz) if self.heatmap.source_events else None,
                val(c.local_rate_hz),
                c.software_groups if c.effective_samples else None,
                c.sua_count if c.effective_samples else None,
                val(c.occupancy_2ms, 100),
                val(c.harmonic_fraction, 100),
            )
            for c in data["channels"]
        }
        self._filter()
