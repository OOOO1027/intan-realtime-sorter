"""右侧“每通道一行”的 Spike 视图：叠加波形 | PC1 × PC2 | 各分类可滑动小窗。"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.types import ChannelConfig, UnitTemplate
from .plots import number, plot
from .state import UIStateStore, build_nan_joined_curves
from .theme import (
    ACCENT_WARNING,
    BG_INPUT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    get_unit_color_rgba,
    unit_glyph,
    unit_symbol,
)

ROW_HEIGHT = 164
UNIT_PANE_WIDTH = 148
MAX_WAVEFORMS = 30
MAX_SCATTER_POINTS = 400
REFRESH_INTERVAL_S = 0.2

_UNSORTED_COLOR = (148, 163, 184, 90)


def _unit_color(unit_id: int, alpha: int = 210) -> tuple[int, int, int, int]:
    if unit_id <= 0:
        return _UNSORTED_COLOR
    return get_unit_color_rgba(unit_id, alpha)


class _UnitPane(QFrame):
    """单个单元的波形小窗（每个 unit 一个，可横向滑动浏览）。"""

    def __init__(self, unit_id: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.unit_id = unit_id
        self.setObjectName("PanelCard")
        self.setFixedSize(UNIT_PANE_WIDTH, ROW_HEIGHT - 55)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(0)

        self.title = QLabel(f"U{unit_id}")
        self.title.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 600;")
        layout.addWidget(self.title)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(BG_INPUT)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.showAxis("left", False)
        self.plot.showAxis("bottom", False)
        self._curve = self.plot.plot(
            [], [], pen=pg.mkPen(_unit_color(unit_id), width=1.0), connect="finite"
        )
        self._template_curve = self.plot.plot(
            [], [], pen=pg.mkPen(TEXT_PRIMARY, width=2), connect="finite"
        )
        self._threshold_line = pg.InfiniteLine(
            pos=-50.0,
            angle=0,
            pen=pg.mkPen(ACCENT_WARNING, width=0.9, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._threshold_line)
        self.plot.setYRange(-260.0, 140.0, padding=0.0)
        layout.addWidget(self.plot, stretch=1)

    def set_threshold(self, threshold_uv: float) -> None:
        """Move the effective detection threshold marker."""
        self._threshold_line.setValue(float(threshold_uv))

    def set_data(
        self,
        x_axis: np.ndarray,
        waveforms: Sequence[np.ndarray],
        template: UnitTemplate | None,
    ) -> None:
        """Refresh the latest waveforms and their mean template."""
        wfs = list(waveforms)[-MAX_WAVEFORMS:]
        xs, ys = build_nan_joined_curves(wfs, x_axis)
        self._curve.setData(xs, ys)
        if template is not None and template.mean_waveform_uv.size == x_axis.size:
            self._template_curve.setData(x_axis, template.mean_waveform_uv)
        elif wfs:
            self._template_curve.setData(x_axis, np.mean(wfs, axis=0))
        else:
            self._template_curve.setData([], [])


class ChannelSpikeRow(QWidget):
    """一行展示一个通道：左叠加 spike、中 PC1 × PC2、右各单元小窗。"""

    channelDoubleClicked = Signal(int)
    focusRequested = Signal(int)

    def __init__(self, channel_index: int, channels: Sequence[ChannelConfig]) -> None:
        super().__init__()
        self.channel_index = int(channel_index)
        self._channels = list(channels)
        self._version = -1
        self._unit_ids: tuple[int, ...] = ()
        self._panes: dict[int, _UnitPane] = {}
        self._unit_curves: dict[int, pg.PlotDataItem] = {}
        self._scatters: dict[int, pg.ScatterPlotItem] = {}
        self._features_ready = False
        self._last_feature_t = 0.0
        self.setFixedHeight(ROW_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 2)
        root.setSpacing(2)

        self.header = QLabel(self._header_text(0.0, 0))
        self.header.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 600;")
        bar = QHBoxLayout()
        self.focus_btn = QPushButton("单道")
        self.focus_btn.clicked.connect(lambda: self.focusRequested.emit(self.channel_index))
        bar.addWidget(self.focus_btn)
        bar.addWidget(self.header, 1)
        root.addLayout(bar)
        self.y_mode = 0
        self.limit = 4
        self.quality = {}
        self._epoch = -1

        body = QHBoxLayout()
        body.setSpacing(6)
        root.addLayout(body, stretch=1)

        self.overlay_plot = plot("", "ms", "µV")
        self.overlay_plot.setMinimumWidth(200)
        self.overlay_plot.setMaximumWidth(320)
        self.overlay_plot.scene().sigMouseClicked.connect(self._on_overlay_clicked)
        self._threshold_line = pg.InfiniteLine(
            pos=-50.0,
            angle=0,
            pen=pg.mkPen(ACCENT_WARNING, width=0.9, style=Qt.PenStyle.DashLine),
        )
        self.overlay_plot.addItem(self._threshold_line)
        self._raw_curve = self.overlay_plot.plot(
            [], [], pen=pg.mkPen((226, 232, 240, 90)), connect="finite"
        )
        body.addWidget(self.overlay_plot, stretch=3)

        self.feature_plot = plot("PC1 × PC2", features=True)
        self.feature_plot.setMinimumWidth(140)
        self.feature_plot.setMaximumWidth(230)
        self._feature_hint = pg.TextItem(
            "无特征（未校准）", color=(120, 132, 150), anchor=(0.5, 0.5)
        )
        self.feature_plot.addItem(self._feature_hint)
        self.feature_plot.setXRange(0.0, 1.0, padding=0.0)
        self.feature_plot.setYRange(0.0, 1.0, padding=0.0)
        self._feature_hint.setPos(0.5, 0.5)
        body.addWidget(self.feature_plot, stretch=3)

        self.unit_scroll = QScrollArea()
        self.unit_scroll.setWidgetResizable(True)
        self.unit_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.unit_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.unit_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.unit_scroll.setMinimumWidth(180)
        self._unit_container = QWidget()
        self._unit_container.setObjectName("RowSurface")
        self.units_layout = QHBoxLayout(self._unit_container)
        self.units_layout.setContentsMargins(0, 0, 0, 0)
        self.units_layout.setSpacing(4)
        self.units_layout.addStretch(1)
        self.unit_scroll.setWidget(self._unit_container)
        body.addWidget(self.unit_scroll, stretch=5)

    def set_channel(self, channel_index: int, channels: Sequence[ChannelConfig]) -> None:
        """Retarget a recycled row and clear previous channel data."""
        ch = int(channel_index)
        if ch == self.channel_index and list(channels) == self._channels:
            return
        self.channel_index = ch
        self._channels = list(channels)
        self._version = -1
        self._last_feature_t = 0.0
        # 先按“当前 unit 集合”把窗格删干净，再置空 unit 记录；顺序反过来会让
        # _ensure_units 丢掉 previous 集合，旧单元窗（U1/U2…）就再也删不掉。
        self._ensure_units(())
        self._unit_ids = (-1,)
        self._raw_curve.setData([], [])
        self._feature_hint.setVisible(True)
        self.header.setText(self._header_text(0.0, 0))

    def _header_text(self, rate_hz: float, unit_count: int) -> str:
        if 0 <= self.channel_index < len(self._channels):
            name = self._channels[self.channel_index].native_name
        else:
            name = f"Ch-{self.channel_index:03d}"
        return f"Ch {self.channel_index:02d} · {name} | {rate_hz:.1f} Hz | {unit_count} 单元"

    def _on_overlay_clicked(self, event) -> None:
        if event.double():
            self.channelDoubleClicked.emit(self.channel_index)

    def _ensure_units(self, unit_ids: Sequence[int]) -> None:
        wanted = tuple(sorted(set(int(u) for u in unit_ids if int(u) >= 0)))
        previews = sorted(wanted, key=lambda u: (u == 0, u))[: self.limit]
        if wanted == self._unit_ids and previews == list(self._panes):
            return
        wanted_set = set(wanted)
        previous = set(self._unit_ids)
        self._unit_ids = wanted
        self._last_feature_t = 0.0

        for uid in previous - wanted_set:
            curve = self._unit_curves.pop(uid, None)
            if curve is not None:
                self.overlay_plot.removeItem(curve)
            scatter = self._scatters.pop(uid, None)
            if scatter is not None:
                self.feature_plot.removeItem(scatter)
        for uid in set(self._panes) - set(previews):
            pane = self._panes.pop(uid, None)
            if pane is not None:
                self.units_layout.removeWidget(pane)
                pane.setParent(None)
                pane.deleteLater()

        for uid in wanted:
            if uid in self._unit_curves:
                continue
            curve = None
            if uid > 0:
                curve = self.overlay_plot.plot(
                    [], [], pen=pg.mkPen(_unit_color(uid), width=1.0), connect="finite"
                )
            self._unit_curves[uid] = curve
            scatter = pg.ScatterPlotItem(
                size=7,
                symbol=unit_symbol(uid),
                pen=None,
                brush=pg.mkBrush(_unit_color(uid, 255)),
            )
            scatter.setVisible(False)
            self.feature_plot.addItem(scatter)
            self._scatters[uid] = scatter
        for uid in previews:
            if uid not in self._panes:
                self._panes[uid] = _UnitPane(uid)
        self._panes = {u: self._panes[u] for u in previews}
        while self.units_layout.count():
            self.units_layout.takeAt(0)
        for pane in self._panes.values():
            self.units_layout.addWidget(pane)
            pane.show()
        self.units_layout.addStretch()
        self._version = -1

        self._features_ready = False
        self.overlay_plot.setYRange(-260.0, 140.0, padding=0.0)

    def update_from_state(self, state: UIStateStore, rate_hz: float) -> None:
        """Refresh measurements independently of waveform revisions."""
        snapshot = state.get_channel_snapshot(self.channel_index)
        units = sorted(set(snapshot.unit_waveforms) | {t.unit_id for t in snapshot.templates})
        if not units:
            units = [0]
        self._ensure_units(units)
        extra = len(units) - len(self._panes)
        threshold_uv = state.get_channel_threshold(self.channel_index, self._threshold_line.value())
        self._threshold_line.setValue(threshold_uv)
        for pane in self._panes.values():
            pane.set_threshold(threshold_uv)
        h = state.get_channel_health().get(self.channel_index)
        sigma = number(h.sigma_uv if h else None)
        grades = []
        for u, pane in self._panes.items():
            grade = self.quality.get((self.channel_index, u), "待评" if u else "未分类")
            grades.append(grade)
            pane.title.setText(f"U{u} {unit_glyph(u)} · {grade}")
        self.header.setText(
            self._header_text(rate_hz, snapshot.unit_count)
            + f"　阈值 {threshold_uv:.1f} µV　σ {sigma} µV　"
            + " / ".join(dict.fromkeys(grades))
            + (f"　另 {extra} 组" if extra else "")
        )
        if snapshot.version == self._version:
            return
        self._version = snapshot.version

        for p in [self.overlay_plot, *[w.plot for w in self._panes.values()]]:
            if self.y_mode == 2:
                p.enableAutoRange(axis="y")
            else:
                p.setYRange(*((-500, 500) if self.y_mode else (-260, 140)), padding=0)
        n_samples = (
            int(snapshot.raw_waveforms[0].size)
            if snapshot.raw_waveforms
            else int(snapshot.templates[0].mean_waveform_uv.size)
            if snapshot.templates
            else 60
        )
        x_axis = np.arange(n_samples, dtype=np.float32) * (
            1000.0 / max(1.0, float(snapshot.sample_rate_hz))
        )
        self.overlay_plot.setXRange(0.0, max(0.1, float(x_axis[-1])), padding=0.02)

        xs, ys = build_nan_joined_curves(snapshot.raw_waveforms[-MAX_WAVEFORMS:], x_axis)
        self._raw_curve.setData(xs, ys)

        tpl_by_unit = {int(t.unit_id): t for t in snapshot.templates}
        for uid, curve in self._unit_curves.items():
            if uid <= 0 or curve is None:
                continue
            xs, ys = build_nan_joined_curves(
                snapshot.unit_waveforms.get(uid, [])[-MAX_WAVEFORMS:], x_axis
            )
            curve.setData(xs, ys)

        for uid, pane in self._panes.items():
            pane.set_data(x_axis, snapshot.unit_waveforms.get(uid, []), tpl_by_unit.get(uid))

        now = time.monotonic()
        if self._epoch != state.epoch_id or now - self._last_feature_t >= 0.5:
            self._epoch = state.epoch_id
            self._last_feature_t = now
            self._refresh_features(state)

    def _refresh_features(self, state: UIStateStore) -> None:
        detail = state.get_channel_detail_snapshot(self.channel_index)
        plotted = False
        for uid, scatter in self._scatters.items():
            coords = detail.feature_coords_by_unit.get(uid)
            if coords is None or coords.size == 0:
                if scatter.isVisible():
                    scatter.setData([], [])
                    scatter.setVisible(False)
                continue
            coords = coords[:MAX_SCATTER_POINTS]
            scatter.setData(coords[:, 0], coords[:, 1])
            scatter.setVisible(True)
            plotted = True
        if plotted:
            self._feature_hint.setVisible(False)
            if not self._features_ready:
                view_box = self.feature_plot.getViewBox()
                view_box.autoRange()
                view_box.disableAutoRange()
                self._features_ready = True
        else:
            self._feature_hint.setVisible(True)
            self._features_ready = False
            self.feature_plot.setXRange(0.0, 1.0, padding=0.0)
            self.feature_plot.setYRange(0.0, 1.0, padding=0.0)


class ChannelSpikePanel(QFrame):
    """可纵向滚动的 32 通道列表，每行对应一个通道的 Spike 视图。"""

    channelDoubleClicked = Signal(int)
    focusRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self._channels: list[ChannelConfig] = []
        self._rows: dict[int, ChannelSpikeRow] = {}
        self._row_pool: list[ChannelSpikeRow] = []
        self._last_refresh = -1.0
        self._metadata_dirty = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Y 轴范围"))
        self.y_combo = QComboBox()
        self.y_combo.addItems(["标准 −260~140", "宽幅 ±500", "逐道自动"])
        bar.addWidget(self.y_combo)
        bar.addWidget(QLabel("每行预览组数"))
        self.preview_combo = QComboBox()
        self.preview_combo.addItems(["最多4组", "全部展开"])
        self._state: UIStateStore | None = None
        self.preview_combo.currentIndexChanged.connect(self._redraw)
        self.y_combo.currentIndexChanged.connect(self._redraw)
        bar.addWidget(self.preview_combo)
        bar.addStretch()
        bar.addWidget(QLabel("双击叠加波形查看详情"))
        layout.addLayout(bar)
        self.quality = {}

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._container = QWidget()
        self._container.setObjectName("RowSurface")
        self._container_layout = QVBoxLayout(self._container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(2)
        self._container_layout.addStretch(1)
        self._scroll.setWidget(self._container)
        layout.addWidget(self._scroll, stretch=1)

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        """Bind the current acquisition channel names and ports."""
        self._channels = list(channels)
        self._metadata_dirty = True

    def _new_row(self, channel_index: int) -> ChannelSpikeRow:
        row = ChannelSpikeRow(channel_index, self._channels)
        row.channelDoubleClicked.connect(self.channelDoubleClicked.emit)
        row.focusRequested.connect(self.focusRequested)
        row.hide()
        self._container_layout.insertWidget(self._container_layout.count() - 1, row)
        self._row_pool.append(row)
        return row

    def set_channels(self, channels: Sequence[int]) -> None:
        """Recycle and order rows by channel number."""
        desired = sorted(dict.fromkeys(int(ch) for ch in channels))
        self._desired_channels = list(desired)
        if not self._metadata_dirty and desired == [
            row.channel_index for row in self._rows.values()
        ]:
            return

        self._metadata_dirty = False
        desired_set = set(desired)
        removed = [row for ch, row in self._rows.items() if ch not in desired_set]
        available = [row for row in self._row_pool if row not in self._rows.values()]
        self._rows = {ch: row for ch, row in self._rows.items() if ch in desired_set}

        for ch_idx in desired:
            row = self._rows.get(ch_idx)
            if row is None:
                if removed:
                    row = removed.pop()
                elif available:
                    row = available.pop()
                else:
                    row = self._new_row(ch_idx)
                row.set_channel(ch_idx, self._channels)
                self._rows[ch_idx] = row
            elif list(self._channels) != row._channels:
                row.set_channel(ch_idx, self._channels)
            row.show()

        for row in removed + available:
            row.hide()

        # 行视图始终按通道号从上到下递增；隐藏行排在末尾。
        ordered = [row for _ch, row in sorted(self._rows.items())]
        hidden = [row for row in self._row_pool if row not in ordered]
        while self._container_layout.count():
            self._container_layout.takeAt(0)
        for row in ordered + hidden:
            self._container_layout.addWidget(row)
        self._container_layout.addStretch(1)
        self._rows = dict(sorted(self._rows.items()))
        self._last_refresh = -1.0

    @property
    def active_channels(self) -> list[int]:
        """Return the ordered channel selection."""
        return list(self._rows.keys())

    def reset_data(self) -> None:
        """清空所有行的波形/散点/单元小窗，保留当前通道列表。"""
        for row in self._row_pool:
            row.set_channel(-1, self._channels)
        self._rows.clear()
        self._metadata_dirty = True
        self.set_channels(list(getattr(self, "_desired_channels", [])))

    def _redraw(self) -> None:
        if self._state is not None:
            self.refresh_from_state(self._state, self._state.get_firing_rates(), force=True)

    def refresh_from_state(
        self, state: UIStateStore, rates: np.ndarray, *, force: bool = False
    ) -> None:
        """Stagger visible rows over five frame intervals."""
        now = time.monotonic()
        # 可见行分批更新，避免一帧内集中重画几十个图。
        self._state = state
        stagger = not force and self.isVisible() and state.get_status_snapshot().running
        if not force and not stagger and now - self._last_refresh < REFRESH_INTERVAL_S:
            return
        self._last_refresh = now
        if not self._rows:
            return

        rows = self._visible_rows()
        if stagger and rows:
            phase = getattr(self, "_phase", 0)
            rows = rows[phase::5]
            self._phase = (phase + 1) % 5
        for ch_idx, row in rows:
            rate = float(rates[ch_idx]) if 0 <= ch_idx < rates.size else 0.0
            row.quality = self.quality
            row.limit = None if self.preview_combo.currentIndex() else 4
            if row.y_mode != self.y_combo.currentIndex():
                row.y_mode = self.y_combo.currentIndex()
                row._version = -1
            row.update_from_state(state, rate)

    def _visible_rows(self) -> list[tuple[int, ChannelSpikeRow]]:
        if not self._rows:
            return []
        scroll_y = self._scroll.verticalScrollBar().value()
        viewport_h = max(ROW_HEIGHT, self._scroll.viewport().height())
        first = max(0, scroll_y // (ROW_HEIGHT + 2))
        last = min(len(self._rows), (scroll_y + viewport_h - 1) // (ROW_HEIGHT + 2) + 1)
        return list(self._rows.items())[first:last]
