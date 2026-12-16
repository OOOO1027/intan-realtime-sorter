"""Independent single-channel workspace."""

from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .plots import IntervalPlot, Spectrum, number, plot, scatter_points, unit_pen
from .state import UIStateStore, build_nan_joined_curves
from .theme import (
    ACCENT_PRIMARY,
    ACCENT_WARNING,
    REFERENCE,
    TEXT_PRIMARY,
    get_unit_color_rgba,
    unit_color,
    unit_glyph,
)


class _Slot(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("PanelCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 1, 3, 3)
        layout.setSpacing(0)
        self.header = QPushButton()
        self.chart = plot()
        self.curve = self.chart.plot(connect="finite")
        self.mean = self.chart.plot(pen=pg.mkPen(TEXT_PRIMARY, width=2))
        layout.addWidget(self.header)
        layout.addWidget(self.chart, 1)
        self.empty()

    def empty(self) -> None:
        """Keep the grid geometry even when no unit occupies this slot."""
        self.uid = None
        self.header.setText("空槽 · 待检出")
        self.header.setEnabled(False)
        self.header.setStyleSheet("")
        self.curve.clear()
        self.mean.clear()


class TDTSnapsWorkbench(QFrame):
    """Inspect a channel independently of the acquisition subscription."""

    thresholdChanged = Signal(int, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._channel_index = 0
        self._session = -1
        self._threshold_uv = -50.0
        self._reference = {}
        self.statistics = {}
        self._state = None
        self._page = 0
        self._selected = None
        self._means = {}
        self._layers = {}
        self.snap_plots = {}
        self.snap_headers = {}
        self._last_trace_version = -1
        self._key = None
        self._last = 0.0
        self._epoch = -1
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.channel_combo = QComboBox()
        self.channel_combo.activated.connect(self._on_channel_combo_activated)
        self.pin_check = QCheckBox("固定本道")
        self.pin_check.toggled.connect(self.channel_combo.setDisabled)
        self.snapshot_btn = QPushButton("快照对比")
        self.snapshot_btn.setToolTip("Take Snapshot · 保存本道均值为浅灰虚线")
        self.snapshot_btn.clicked.connect(self._capture)
        clear = QPushButton("清除快照")
        clear.clicked.connect(self._forget)
        self.thr_label = QLabel()
        for w in (self.channel_combo, self.pin_check, self.snapshot_btn, clear, self.thr_label):
            bar.addWidget(w)
        for delta in (-5, -1, 1, 5):
            b = QPushButton(f"{delta:+}")
            b.clicked.connect(lambda _, d=delta: self._apply(self._threshold_uv + d))
            bar.addWidget(b)
        self._info_label = QLabel()
        bar.addWidget(self._info_label, 1)
        root.addLayout(bar)
        self.trace_plot = plot("", "时间 (s)", "µV")
        self.trace_plot.setFixedHeight(128)
        self.trace_curve = self.trace_plot.plot(pen=REFERENCE)
        self.peaks = self.trace_plot.plot(
            pen=None, symbol="t", symbolBrush=ACCENT_PRIMARY, symbolSize=6
        )
        self.trace_thr_line = pg.InfiniteLine(
            angle=0,
            pos=-50,
            movable=True,
            bounds=(-5000, -1),
            pen=pg.mkPen(ACCENT_WARNING, style=Qt.DashLine, width=1.5),
        )
        self.trace_plot.addItem(self.trace_thr_line)
        self.trace_thr_line.sigPositionChanged.connect(self._preview)
        self.trace_thr_line.sigPositionChangeFinished.connect(
            lambda: self._apply(self.trace_thr_line.value())
        )
        self._preview()
        root.addWidget(self.trace_plot)
        mid = QHBoxLayout()
        root.addLayout(mid, 1)
        left = QVBoxLayout()
        controls = QHBoxLayout()
        self.count = QLabel("叠加波形")
        self.y_combo = QComboBox()
        self.y_combo.addItems(["标准 −260~140", "宽幅 ±500", "自动"])
        self.y_combo.currentIndexChanged.connect(self._redraw)
        controls.addWidget(self.count, 1)
        controls.addWidget(self.y_combo)
        left.addLayout(controls)
        self.zoom = plot("", "ms", "µV")
        left.addWidget(self.zoom, 1)
        mid.addLayout(left, 1)
        center = QVBoxLayout()
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        center.addWidget(self.legend)
        self.feature_plot = plot("PC1 × PC2", features=True)
        self.scatter = pg.ScatterPlotItem()
        self.feature_plot.addItem(self.scatter)
        center.addWidget(self.feature_plot, 1)
        mid.addLayout(center, 1)
        right = QVBoxLayout()
        pager = QHBoxLayout()
        self.prev_btn = QPushButton("上一页")
        self.next_btn = QPushButton("下一页")
        self.pages = QLabel("1/1")
        self._snap_empty_label = QLabel("等待 Spike")
        self.prev_btn.clicked.connect(lambda: self._turn(-1))
        self.next_btn.clicked.connect(lambda: self._turn(1))
        for w in (self._snap_empty_label, self.prev_btn, self.pages, self.next_btn):
            pager.addWidget(w)
        right.addLayout(pager)
        grid = QGridLayout()
        self.slots = [_Slot() for _ in range(4)]
        for i, s in enumerate(self.slots):
            grid.addWidget(s, i // 2, i % 2)
            s.header.clicked.connect(lambda _, w=s: self._select(w.uid))
            s.chart.scene().sigMouseClicked.connect(lambda _, w=s: self._select(w.uid))
        right.addLayout(grid, 1)
        mid.addLayout(right, 1)
        bottom = QWidget()
        bottom.setFixedHeight(189)
        row = QHBoxLayout(bottom)
        row.setContentsMargins(0, 0, 0, 0)
        self.voltage = Spectrum("电压 PSD")
        self.rhythm = Spectrum("事件节律 · 1 ms", rhythm=True)
        row.addWidget(self.voltage, 1)
        row.addWidget(self.rhythm, 1)
        quality = QVBoxLayout()
        first = QHBoxLayout()
        self.interval_combo = QComboBox()
        self.interval_combo.addItems(["ISI 0–50 ms", "ACG ±50 ms"])
        self.interval_combo.currentIndexChanged.connect(self._redraw)
        self.grade = QLabel()
        first.addWidget(self.interval_combo)
        first.addWidget(self.grade, 1)
        self.metrics = QLabel()
        self.metrics.setObjectName("MutedLabel")
        self.intervals = IntervalPlot()
        quality.addLayout(first)
        quality.addWidget(self.metrics)
        quality.addWidget(self.intervals, 1)
        row.addLayout(quality, 1)
        root.addWidget(bottom)

    @property
    def focused_channel(self) -> int:
        """Return the pinned or manually chosen channel."""
        return self._channel_index

    def _preview(self) -> None:
        self.thr_label.setText(f"阈值 {self.trace_thr_line.value():.1f} µV")

    def _apply(self, value: float) -> None:
        self.set_threshold_uv(min(-1.0, max(-5000.0, value)))
        self.thresholdChanged.emit(self.focused_channel, self._threshold_uv)

    def set_threshold_uv(self, threshold_uv: float) -> None:
        """Show the actual local threshold without sending a change."""
        self._threshold_uv = threshold_uv
        self.trace_thr_line.setValue(threshold_uv)

    def _on_channel_combo_activated(self, index: int) -> None:
        self.set_channel(self.channel_combo.itemData(index))

    def set_channel(self, channel_index: int) -> None:
        """Change focus without modifying subscriptions."""
        if not self.pin_check.isChecked() and channel_index != self.focused_channel:
            self._channel_index = channel_index
            self._reference.clear()
            self.reset_data()
        self.channel_combo.setCurrentIndex(self.channel_combo.findData(self.focused_channel))

    def _capture(self) -> None:
        self._reference = {u: w.copy() for u, w in self._means.items()}
        self._redraw()

    def _forget(self) -> None:
        self._reference.clear()
        self._redraw()

    def select_unit(self, uid: int) -> None:
        """Reveal a requested unit on its actual page."""
        self._redraw()
        if uid in self._means:
            self._page = sorted(self._means).index(uid) // 4
            self._select(uid)
        else:
            self._info_label.setText(f"U{uid} · 当前无片段")

    def _select(self, uid: int | None) -> None:
        if uid is not None:
            self._selected = uid
            self._redraw()

    def _turn(self, step: int) -> None:
        self._page += step
        self._redraw()

    def _redraw(self) -> None:
        self._key = None
        if self._state:
            self.refresh_from_state(self._state, self._state.get_firing_rates())

    def reset_data(self) -> None:
        """Clear transient layers while retaining same-channel references."""
        self._key = None
        self._page = 0
        self._selected = None
        self._last_trace_version = -1
        self._means.clear()
        self.trace_curve.clear()
        self.peaks.clear()
        self.zoom.clear()
        self._layers.clear()
        self.scatter.clear()
        self.snap_plots.clear()
        self.snap_headers.clear()
        for s in self.slots:
            s.empty()
        self._snap_empty_label.show()
        self._snap_empty_label.setText("等待 Spike")
        self.legend.clear()
        self.count.setText("显示 0/0")
        self.grade.clear()
        self.metrics.clear()
        self.intervals.display({}, 1, False)
        self.voltage.display({})
        self.rhythm.display({})

    def refresh_from_state(self, state: UIStateStore, rates_hz: np.ndarray) -> None:
        """Refresh the trace every tick and throttle heavier layers on live data."""
        self._state = state
        if self._session != state.session_id:
            self._session = state.session_id
            self._epoch = -1
            self._reference.clear()
            self.channel_combo.clear()
            for c in state.channels:
                self.channel_combo.addItem(
                    f"Ch {c.channel_index:03d} · {c.native_name}", c.channel_index
                )
            self.pin_check.setChecked(False)
            self.set_channel(min(self.focused_channel, self.channel_combo.count() - 1))
        ch = self.focused_channel
        active = ch in state.get_active_channels()
        if self._epoch != state.epoch_id:
            self._epoch = state.epoch_id
            self.reset_data()
        if not self.trace_thr_line.moving:
            self.set_threshold_uv(state.get_channel_threshold(ch, self._threshold_uv))
        rev, _, end = state.display_clock()
        if rev != self._last_trace_version:
            self._last_trace_version = rev
            trace = state.get_channel_trace_snapshot(ch)
            stop = end / trace.sample_rate_hz
            t = np.linspace(stop - trace.duration_s, stop, len(trace.samples_uv), endpoint=False)
            self.trace_curve.setData(t, trace.samples_uv)
            if len(t):
                self.trace_plot.setXRange(t[0], stop, padding=0)
        self._info_label.setText(f"{rates_hz[ch]:.1f} Hz" if active else "未激活 · 请加入观察组")
        key = (state.get_channel_version_and_unit_count(ch), active, id(self.statistics))
        now = time.monotonic()
        if self._key == key or (
            self._key and now - self._last < 0.18 and state.get_status_snapshot().running
        ):
            return
        self._last = now
        self._key = key
        snap = state.get_channel_snapshot(ch)
        detail = state.get_channel_detail_snapshot(ch)
        fs = snap.sample_rate_hz
        waves = snap.unit_waveforms if active else {}
        self._means = {uid: np.mean(w, axis=0) for uid, w in waves.items()}
        if active:
            self._means.update({t.unit_id: t.mean_waveform_uv for t in snap.templates})
        ids = sorted(self._means)
        self._snap_empty_label.setVisible(not ids)
        self._snap_empty_label.setText("等待 Spike" if active else "未激活")
        self.snapshot_btn.setEnabled(bool(ids))
        self.legend.setText("   ".join(f"{unit_glyph(u)} U{u}" for u in ids))
        self.count.setText(
            f"显示 {sum(min(30, len(w)) for w in waves.values())}/{sum(map(len, waves.values()))}"
        )
        wanted = set(ids) | set(self._reference)
        if wanted != set(self._layers):
            self.zoom.clear()
            self._layers = {
                u: (
                    self.zoom.plot(connect="finite", pen=pg.mkPen(get_unit_color_rgba(u, 100))),
                    self.zoom.plot(pen=unit_pen(u)),
                    self.zoom.plot(pen=pg.mkPen(REFERENCE, style=Qt.DashLine, width=2)),
                )
                for u in sorted(wanted)
            }
        for u, (cloud, mean, ref) in self._layers.items():
            w = self._means.get(u, np.empty(0))
            x = np.arange(len(w)) * 1000 / fs
            cloud.setData(*build_nan_joined_curves(waves.get(u, [])[-30:], x))
            mean.setData(x, w)
            reference = self._reference.get(u, np.empty(0))
            ref.setData(np.arange(len(reference)) * 1000 / fs, reference)
        pages = max(1, (len(ids) + 3) // 4)
        self._page = min(max(0, self._page), pages - 1)
        self.pages.setText(f"{self._page + 1}/{pages}")
        self.prev_btn.setEnabled(self._page > 0)
        self.next_btn.setEnabled(self._page + 1 < pages)
        page = ids[4 * self._page : 4 * self._page + 4]
        if self._selected not in page:
            self._selected = next((u for u in page if u), 0)
        metrics = {
            u.unit_id: u.metrics for u in self.statistics.get("units", []) if u.channel_index == ch
        }
        self.snap_plots.clear()
        self.snap_headers.clear()
        for i, s in enumerate(self.slots):
            if i >= len(page):
                if s.uid is not None:
                    s.empty()
                continue
            uid = page[i]
            s.uid = uid
            self.snap_plots[uid] = s.chart
            self.snap_headers[uid] = s.header
            s.header.setEnabled(True)
            grade = metrics[uid].grade if uid in metrics else ("待评" if uid else "未分类")
            s.header.setText(f"U{uid} {unit_glyph(uid)} · {grade}")
            s.header.setStyleSheet(
                f"border-bottom:2px solid {unit_color(uid)};"
                + ("background:#284867;" if uid == self._selected else "")
            )
            w = self._means[uid]
            x = np.arange(len(w)) * 1000 / fs
            s.curve.setData(
                *build_nan_joined_curves(waves.get(uid, [])[-30:], x), pen=unit_color(uid)
            )
            s.mean.setData(x, w)
        for p in [self.zoom, *self.snap_plots.values()]:
            mode = self.y_combo.currentIndex()
            if mode == 2:
                p.enableAutoRange(axis="y")
            else:
                p.setYRange(*((-500, 500) if mode else (-260, 140)), padding=0)
        scatter_points(
            self.scatter,
            {u: xy for u, xy in detail.feature_coords_by_unit.items() if u in ids},
            self._selected,
        )
        groups = detail.timestamps_by_unit if active else {}

        if active:
            tx, ty = state.recent_peaks(ch)
            self.peaks.setData(tx, ty)
        else:
            self.peaks.clear()
        u = self._selected
        ratio = self.intervals.display(
            {u: groups.get(u, [])}, fs, bool(self.interval_combo.currentIndex())
        )
        m = metrics.get(u) if page else None
        if m:
            ratio = f"{number(m.isi_violation_rate, 100, 2)}%"
        self.grade.setText(
            f"U{u} · {m.grade if m else '待评'} · ISI<2ms {ratio}" if page else "等待单元"
        )
        if m:
            self.grade.setToolTip(m.grade_reason)
            occ = self.statistics["unit_occupancy"].get((ch, u))
            self.metrics.setText(
                f"SNR {number(m.ptp_snr)} · FWHM {number(m.fwhm_us)} µs · "
                f"谷峰 {number(m.trough_to_peak_ms, 1, 2)} ms · {m.waveform_type}\n"
                f"泊松比 {number(m.isi_poisson_ratio, 1, 2)}"
                f" · 正负比 {number(m.pos_neg_symmetry_ratio, 1, 2)}"
                f" · 2ms占窗 {number(occ, 100)}%"
            )
        else:
            self.metrics.clear()
