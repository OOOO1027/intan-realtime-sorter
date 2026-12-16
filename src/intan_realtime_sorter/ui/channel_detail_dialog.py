"""Channel detail with separate unit intervals and quality metrics."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .plots import IntervalPlot, number, plot, scatter_points, unit_pen
from .state import UIStateStore
from .theme import unit_glyph


class ChannelDetailDialog(QDialog):
    """Inspect independent spike trains and waveform morphology."""

    def __init__(
        self, channel_index: int, state: UIStateStore, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._channel_index = channel_index
        self._state = state
        self._key = None
        self.statistics = {}
        self.setWindowTitle(f"通道详情 · {state.get_channel_name(channel_index)}")
        self.resize(1110, 520)
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.unit_combo = QComboBox()
        self.unit_combo.addItem("全部单元", None)
        self.interval_combo = QComboBox()
        self.interval_combo.addItems(["ISI · 0–50 ms", "ACG · ±50 ms"])
        self.isi_stats_label = QLabel()
        for w in (self.unit_combo, self.interval_combo, self.isi_stats_label):
            bar.addWidget(w)
        bar.addStretch()
        root.addLayout(bar)
        charts = QHBoxLayout()
        self.wave = plot("均值模板", "ms", "µV")
        self.scatter_plot = plot("PC1 × PC2", features=True)
        self.scatter_item = pg.ScatterPlotItem()
        self.scatter_plot.addItem(self.scatter_item)
        self.isi_plot = IntervalPlot()
        for p in (self.wave, self.scatter_plot, self.isi_plot):
            charts.addWidget(p, 1)
        root.addLayout(charts, 3)
        headers = [
            "单元",
            "等级",
            "峰数",
            "SNR",
            "FWHM µs",
            "谷峰 ms",
            "波形型",
            "正负比",
            "ISI<2ms %",
            "泊松比",
            "原因",
        ]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        root.addWidget(self.table, 2)
        self.unit_combo.currentIndexChanged.connect(self.refresh)
        self.interval_combo.currentIndexChanged.connect(self.refresh)
        self.refresh()

    @property
    def channel_index(self) -> int:
        """Return the channel bound to this dialog."""
        return self._channel_index

    def refresh(self) -> None:
        """Refresh the selected unit, never interleaving unrelated spike trains."""
        ch = self.channel_index
        state = self._state
        key = (
            state.get_channel_version_and_unit_count(ch),
            self.unit_combo.currentData(),
            self.interval_combo.currentIndex(),
            id(self.statistics),
        )
        if key == self._key:
            return
        self._key = key
        d = state.get_channel_detail_snapshot(ch)
        fs = d.sample_rate_hz
        waves = state.get_channel_snapshot(ch).unit_waveforms
        means = {u: np.mean(w, axis=0) for u, w in waves.items()}
        means.update({t.unit_id: t.mean_waveform_uv for t in d.templates})
        ids = sorted(set(d.timestamps_by_unit) | set(means))
        combo = self.unit_combo
        if ids != [combo.itemData(i) for i in range(1, combo.count())]:
            selected = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("全部单元", None)
            for u in ids:
                combo.addItem(f"{unit_glyph(u)} U{u}", u)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
            combo.blockSignals(False)
        selected = combo.currentData()
        scatter_points(self.scatter_item, d.feature_coords_by_unit, selected)
        self.wave.clear()
        for u, w in means.items():
            if selected in (None, u):
                self.wave.plot(np.arange(len(w)) * 1000 / fs, w, pen=unit_pen(u))
        groups = {u: t for u, t in d.timestamps_by_unit.items() if selected in (None, u)}
        if selected is None and any(u > 0 for u in groups):
            groups.pop(0, None)
        ratio = self.isi_plot.display(groups, fs, bool(self.interval_combo.currentIndex()))
        self.isi_stats_label.setText(f"实时违规率（ISI < 2 ms） {ratio}")
        metrics = {
            u.unit_id: u.metrics for u in self.statistics.get("units", []) if u.channel_index == ch
        }
        self.table.setRowCount(len(ids))
        for i, u in enumerate(ids):
            m = metrics.get(u)
            values = [f"{unit_glyph(u)} U{u}"]
            if m:
                values.extend(
                    [
                        m.grade,
                        str(m.n_spikes),
                        number(m.ptp_snr),
                        number(m.fwhm_us),
                        number(m.trough_to_peak_ms, 1, 2),
                        m.waveform_type,
                        number(m.pos_neg_symmetry_ratio, 1, 2),
                        number(m.isi_violation_rate, 100, 2),
                        number(m.isi_poisson_ratio, 1, 2),
                        m.grade_reason,
                    ]
                )
            else:
                values.extend(["未分类" if not u else "样本积累中"] + ["—"] * 9)
            for j, value in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
