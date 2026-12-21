"""右侧“每通道一行”的 Spike 视图：叠加波形 | PCA 3D特征空间(2维展示) | 各分类可滑动小窗。"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.statistics import EpochSnapshot
from ..core.types import ChannelConfig, UnitTemplate
from .state import UIStateStore, build_nan_joined_curves, format_firing_rate
from .theme import (
    BG_PLOT,
    PLOT_BORDER,
    PLOT_FG,
    PLOT_MUTED,
    combo_style_rules,
    get_unit_color_rgba,
    unit_glyph,
    unit_symbol,
)

ROW_HEIGHT = 136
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
        self.setObjectName("UnitPane")
        self.setFixedSize(UNIT_PANE_WIDTH, ROW_HEIGHT - 34)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(0)

        self.title = QLabel(f"U{unit_id}")
        self.title.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 10px; font-weight: 600;")
        layout.addWidget(self.title)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(BG_PLOT)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.showAxis("left", False)
        self.plot.showAxis("bottom", False)
        self._curve = self.plot.plot(
            [], [], pen=pg.mkPen(_unit_color(unit_id), width=1.0), connect="finite"
        )
        self._template_curve = self.plot.plot(
            [], [], pen=pg.mkPen("#FFFFFF", width=1.6), connect="finite"
        )
        self._template_has_data = False
        self._threshold_line = pg.InfiniteLine(
            pos=-50.0,
            angle=0,
            pen=pg.mkPen("#94A3B8", width=0.9, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._threshold_line)
        self.plot.setYRange(-260.0, 140.0, padding=0.0)
        layout.addWidget(self.plot, stretch=1)

    def set_threshold(self, threshold_uv: float) -> None:
        self._threshold_line.setValue(float(threshold_uv))

    def bind_unit(self, unit_id: int) -> None:
        """复用回收的单元窗：换绑到新的 unit，重设标题与曲线颜色。"""
        self.unit_id = int(unit_id)
        self.title.setText(f"U{self.unit_id}")
        self._curve.setPen(pg.mkPen(_unit_color(self.unit_id), width=1.0))
        self._curve.setData([], [])
        if self._template_has_data:
            self._template_curve.setData([], [])
            self._template_has_data = False

    def set_data(
        self,
        x_axis: np.ndarray,
        waveforms: Sequence[np.ndarray],
        template: UnitTemplate | None,
        total: int = 0,
    ) -> None:
        """Plot a limited history with a high-contrast mean or calibration template."""
        wfs = list(waveforms)[:MAX_WAVEFORMS]
        xs, ys = build_nan_joined_curves(wfs, x_axis)
        self._curve.setData(xs, ys)
        if wfs:
            self._template_curve.setData(x_axis, np.mean(wfs, axis=0))
            self._template_has_data = True
        elif template is not None and template.mean_waveform_uv.size == x_axis.size:
            self._template_curve.setData(x_axis, template.mean_waveform_uv)
            self._template_has_data = True
        elif self._template_has_data:
            # 在线 GMM 没有模板曲线；曲线本来就空时不必每帧再 setData 一次。
            self._template_curve.setData([], [])
            self._template_has_data = False
        name = "U0 未分组" if not self.unit_id else f"{unit_glyph(self.unit_id)} U{self.unit_id}"
        self.title.setText(f"{name}\n预览 {len(wfs)} 条 / 共 {total} 条")


class ChannelSpikeRow(QWidget):
    """一行展示一个通道：左叠加 spike、中 PCA 3D特征空间(2维展示)、右各单元小窗。"""

    channelDoubleClicked = Signal(int)

    def __init__(self, channel_index: int, channels: Sequence[ChannelConfig]) -> None:
        super().__init__()
        self.channel_index = int(channel_index)
        self._channels = list(channels)
        self._version = -1
        self._unit_ids: tuple[int, ...] = ()
        self._panes: dict[int, _UnitPane] = {}
        self._unit_curves: dict[int, pg.PlotDataItem] = {}
        self._scatters: dict[int, pg.ScatterPlotItem] = {}
        # 槽位：unit 集合变化时换绑复用，不新建/销毁窗口、曲线和散点。
        self._unit_slots: list[_UnitPane] = []
        self._unit_curve_slots: list[pg.PlotDataItem] = []
        self._unit_scatter_slots: list[pg.ScatterPlotItem] = []
        self._features_ready = False
        self._last_feature_t = 0.0
        self._last_update_t = 0.0
        self.setFixedHeight(ROW_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 2)
        root.setSpacing(2)

        self.header = QLabel(self._header_text(0.0, 0))
        self.header.setStyleSheet(f"color: {PLOT_FG}; font-size: 11px; font-weight: 600;")
        root.addWidget(self.header)

        body = QHBoxLayout()
        body.setSpacing(6)
        root.addLayout(body, stretch=1)

        self.overlay_plot = pg.PlotWidget()
        self.overlay_plot.setBackground(BG_PLOT)
        self.overlay_plot.setMenuEnabled(False)
        self.overlay_plot.hideButtons()
        self.overlay_plot.setMouseEnabled(x=False, y=False)
        self.overlay_plot.showAxis("left", True)
        self.overlay_plot.showAxis("bottom", True)
        self.overlay_plot.showGrid(x=True, y=True, alpha=0.16)
        tick_font = QFont("Microsoft YaHei", 7)
        for axis_name in ("left", "bottom"):
            axis = self.overlay_plot.getAxis(axis_name)
            axis.setStyle(tickFont=tick_font)
            axis.setTextPen(PLOT_FG)
        self.overlay_plot.getAxis("left").setLabel("µV", color=PLOT_FG, size="7pt")
        self.overlay_plot.getAxis("bottom").setLabel("ms", color=PLOT_FG, size="7pt")
        self.overlay_plot.setMinimumWidth(200)
        self.overlay_plot.setMaximumWidth(320)
        self.overlay_plot.scene().sigMouseClicked.connect(self._on_overlay_clicked)
        self._threshold_line = pg.InfiniteLine(
            pos=-50.0,
            angle=0,
            pen=pg.mkPen("#94A3B8", width=0.9, style=Qt.PenStyle.DashLine),
        )
        self.overlay_plot.addItem(self._threshold_line)
        self._raw_curve = self.overlay_plot.plot(
            [], [], pen=pg.mkPen((226, 232, 240, 90)), connect="finite"
        )
        self._drag_mean = self.overlay_plot.plot(pen=pg.mkPen("#FFFFFF", width=2))
        self._preview = False
        body.addWidget(self.overlay_plot, stretch=3)

        self.feature_plot = pg.PlotWidget()
        self.feature_plot.setBackground(BG_PLOT)
        self.feature_plot.setStyleSheet(
            f"QGraphicsView {{ border: 1px solid {PLOT_BORDER}; border-radius: 2px; }}"
        )
        self.feature_plot.setMenuEnabled(False)
        self.feature_plot.hideButtons()
        self.feature_plot.setMouseEnabled(x=False, y=False)
        self.feature_plot.showAxis("left", False)
        self.feature_plot.showAxis("bottom", False)
        self.feature_plot.setMinimumWidth(140)
        self.feature_plot.setMaximumWidth(230)
        self._feature_hint = pg.TextItem(
            "无特征（未校准）", color=(150, 150, 150), anchor=(0.5, 0.5)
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
        self._unit_layout = QHBoxLayout(self._unit_container)
        self._unit_layout.setContentsMargins(0, 0, 0, 0)
        self._unit_layout.setSpacing(4)
        self._unit_layout.addStretch(1)
        self.unit_scroll.setWidget(self._unit_container)
        body.addWidget(self.unit_scroll, stretch=5)

    def set_channel(self, channel_index: int, channels: Sequence[ChannelConfig]) -> None:
        ch = int(channel_index)
        if ch == self.channel_index and list(channels) == self._channels:
            return
        self.channel_index = ch
        self._channels = list(channels)
        self._version = -1
        self._last_refresh = 0.0
        self._last_update_t = 0.0
        # 先按“当前 unit 集合”把窗格删干净，再置空 unit 记录；顺序反过来会让
        # _ensure_units 丢掉 previous 集合，旧单元窗（U1/U2…）就再也删不掉。
        self._ensure_units(())
        self._unit_ids = (-1,)
        self._last_feature_t = 0
        self._drag_mean.setData([], [])
        self._preview = False
        self.unit_scroll.show()
        self._raw_curve.setData([], [])
        self._feature_hint.setVisible(True)
        self.header.setText(self._header_text(0.0, 0))

    def _header_text(self, rate_hz: float, unit_count: int) -> str:
        if 0 <= self.channel_index < len(self._channels):
            name = self._channels[self.channel_index].native_name
        else:
            name = f"Ch-{self.channel_index:03d}"
        rate = format_firing_rate(rate_hz)
        return f"Ch {self.channel_index:02d} · {name} | {rate} | {unit_count} 单元组"

    def _on_overlay_clicked(self, event) -> None:
        if event.double():
            self.channelDoubleClicked.emit(self.channel_index)

    def _ensure_units(self, unit_ids: Sequence[int]) -> None:
        wanted = tuple(sorted(set(int(u) for u in unit_ids if int(u) >= 0)))
        if wanted == self._unit_ids:
            return
        old_uids = self._unit_ids
        self._unit_ids = wanted

        # 在线重聚类会频繁产生新的 unit 编号。单元窗、叠加曲线和特征散点都按
        # “槽位”复用：槽位只增不减，新 unit 换绑到已有槽位，不再反复销毁/新建
        # pg.PlotWidget（实测新建一个单元窗约 50 ms，高发放率下足以占满 UI 线程）。
        while len(self._unit_slots) < len(wanted):
            pane = _UnitPane(0)
            self._unit_slots.append(pane)
            self._unit_layout.insertWidget(self._unit_layout.count() - 1, pane)
            curve = self.overlay_plot.plot(
                [], [], pen=pg.mkPen(_unit_color(1), width=1.0), connect="finite"
            )
            self._unit_curve_slots.append(curve)
            scatter = pg.ScatterPlotItem(
                size=6, pen=None, brush=pg.mkBrush(_unit_color(1, 200))
            )
            scatter.setVisible(False)
            self.feature_plot.addItem(scatter)
            self._unit_scatter_slots.append(scatter)

        old_slot_for_uid = {uid: i for i, uid in enumerate(old_uids)}
        for i, pane in enumerate(self._unit_slots):
            if i >= len(wanted):
                if not pane.isHidden():
                    pane.hide()
                    # 小窗隐藏后，叠加曲线和散点仍在另两个图上，需一起清掉。
                    self._unit_curve_slots[i].setData([], [])
                    self._unit_scatter_slots[i].setData([], [])
                    self._unit_scatter_slots[i].hide()
                continue
            uid = wanted[i]
            if old_slot_for_uid.get(uid) != i:
                # 该槽位换绑到了另一个 unit：重置标题/颜色/散点旧数据。
                pane.bind_unit(uid)
                self._unit_curve_slots[i].setPen(pg.mkPen(_unit_color(uid), width=1.0))
                scatter = self._unit_scatter_slots[i]
                scatter.setBrush(pg.mkBrush(_unit_color(uid, 230)))
                scatter.setSymbol(unit_symbol(uid))
                scatter.setData([], [])
                scatter.setVisible(False)
            if uid == 0:
                # U0 不画叠加曲线（与旧行为一致），槽位曲线清空避免残留。
                self._unit_curve_slots[i].setData([], [])
            if pane.isHidden():
                pane.show()

        self._panes = {uid: self._unit_slots[i] for i, uid in enumerate(wanted)}
        self._unit_curves = {
            uid: (self._unit_curve_slots[i] if uid > 0 else None)
            for i, uid in enumerate(wanted)
        }
        self._scatters = {
            uid: self._unit_scatter_slots[i] for i, uid in enumerate(wanted)
        }

        self._features_ready = False
        self.overlay_plot.setYRange(-260.0, 140.0, padding=0.0)

    def show_mean(self, state: UIStateStore, rate_hz: float) -> None:
        """Keep a reused row cheap during a drag, with no stale feature points."""
        if self._preview:
            return
        self._preview = True
        snap = state.get_channel_snapshot(self.channel_index)
        name = state.get_channel_name(self.channel_index)
        rate = format_firing_rate(rate_hz)
        self.header.setText(f"{name}   |   本段 {rate}   ·   拖动预览")
        self._raw_curve.setData([], [])
        for curve in self._unit_curves.values():
            if curve is not None:
                curve.setData([], [])
        for scatter in self._scatters.values():
            scatter.hide()
        self._feature_hint.hide()
        self.unit_scroll.hide()
        if snap.raw_waveforms:
            mean = np.mean(snap.raw_waveforms[-MAX_WAVEFORMS:], axis=0)
            x = np.arange(len(mean)) * 1000 / snap.sample_rate_hz
            self.overlay_plot.setXRange(0, x[-1], padding=0.02)
            self.overlay_plot.setYRange(-260, 140, padding=0)
            self._drag_mean.setData(x, mean)

    def update_from_state(
        self,
        state: UIStateStore,
        rate_hz: float,
        epoch: EpochSnapshot | None = None,
        metric: str = "本地",
    ) -> None:
        """Pair the live waveform preview with counts from the displayed epoch."""
        if self._preview:
            self._preview = False
            self._drag_mean.setData([], [])
            self.unit_scroll.show()
            self._last_feature_t = 0
            self._version = -1
        snapshot = state.get_channel_snapshot(self.channel_index)
        units = sorted(
            set(snapshot.unit_totals) | set(snapshot.unit_waveforms)
            | {t.unit_id for t in snapshot.templates}
        )
        if not units:
            units = [0]
        self._ensure_units(units)
        threshold_uv = state.get_channel_threshold(self.channel_index, self._threshold_line.value())
        self._threshold_line.setValue(threshold_uv)
        for pane in self._panes.values():
            pane.set_threshold(threshold_uv)
        count = snapshot.unit_count
        result = snapshot.result_label
        # 波形和各组总数同取一次快照。分级仍用最近结算的联合组。
        total = sum(snapshot.unit_totals.values())
        unassigned = snapshot.unit_totals.get(0, 0)
        if total:
            result = f"{total} 峰 · 未分组 {unassigned}"
        if epoch and self.channel_index < len(epoch.channels):
            channel = epoch.channels[self.channel_index]
            groups = epoch.units_by_channel.get(self.channel_index, ())
            count = len(groups)
            good = sum(u.grade_code == "SUA" for u in groups)
            result = (
                f"{total} 峰 · 未分组 {unassigned} · 良好分离 {good}"
                if total or channel.status == "观察中"
                else "本地无峰" if channel.status == "无事件" else channel.status
            )
        title = self._header_text(rate_hz, count).replace(" | ", f" | 本段{metric} ", 1)
        if result:
            title += "  |  " + result
        self.header.setText(title)
        if snapshot.version == self._version:
            return
        self._version = snapshot.version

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

        xs, ys = build_nan_joined_curves(snapshot.raw_waveforms[:MAX_WAVEFORMS], x_axis)
        self._raw_curve.setData(xs, ys)

        tpl_by_unit = {int(t.unit_id): t for t in snapshot.templates}
        for uid, curve in self._unit_curves.items():
            if uid <= 0 or curve is None:
                continue
            xs, ys = build_nan_joined_curves(
                snapshot.unit_waveforms.get(uid, [])[:MAX_WAVEFORMS], x_axis
            )
            curve.setData(xs, ys)

        for uid, pane in self._panes.items():
            pane.set_data(
                x_axis, snapshot.unit_waveforms.get(uid, []), tpl_by_unit.get(uid),
                snapshot.unit_totals.get(uid, 0),
            )

        now = time.monotonic()
        if now - self._last_feature_t >= 0.5:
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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        # 整个标签页内容区统一为纯黑底 + 浅色文字
        self.setStyleSheet(
            f"""
            QFrame#PanelCard {{ background-color: {BG_PLOT}; border: none; border-radius: 0px; }}
            QFrame#UnitPane {{ background-color: {BG_PLOT}; border: 1px solid {PLOT_BORDER};
                                border-radius: 3px; }}
            QWidget {{ background-color: {BG_PLOT}; color: {PLOT_FG}; }}
            QLabel {{ background: transparent; color: {PLOT_FG}; }}
            QScrollArea {{ background-color: {BG_PLOT}; border: none; }}
            {combo_style_rules()}
            """
        )
        self._channels: list[ChannelConfig] = []
        self._rows: dict[int, ChannelSpikeRow] = {}
        self._row_pool: list[ChannelSpikeRow] = []
        self._last_refresh = 0.0
        self._row_cursor = 0
        self._metadata_dirty = False
        self.dragging = False
        self.epoch: EpochSnapshot | None = None
        self.rate_source = "本地"
        self._state: UIStateStore | None = None
        self._rates = np.empty(0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        self._header_row = QHBoxLayout()
        self._header_row.setContentsMargins(0, 0, 0, 0)
        self._header_row.setSpacing(8)
        header = QLabel(
            "逐通道 Spike 视图：叠加波形 | 波形特征 | 分组预览 · 灰白原波形 · 彩色分组 · 白线均值"
        )
        header.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 13px; font-weight: 600;")
        header.setToolTip("Ch 是通道编号，U 是分组编号。U0 未分组。µV 是微伏，ms 是毫秒。")
        self._header_row.addWidget(header)
        self._header_row.addStretch(1)
        layout.addLayout(self._header_row)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._container = QWidget()
        self._container_layout = QVBoxLayout(self._container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(2)
        self._container_layout.addStretch(1)
        self._scroll.setWidget(self._container)
        layout.addWidget(self._scroll, stretch=1)
        bar = self._scroll.verticalScrollBar()
        bar.sliderPressed.connect(self._start_drag)
        bar.valueChanged.connect(self._preview_visible)
        bar.sliderReleased.connect(self._end_drag)

    def _start_drag(self) -> None:
        self.dragging = True
        self._preview_visible()

    def _preview_visible(self) -> None:
        if self.dragging and self._state is not None:
            for ch, row in self._visible_rows():
                row.show_mean(self._state, self._rates[ch] if ch < len(self._rates) else np.nan)

    def _end_drag(self) -> None:
        self.dragging = False
        self._last_refresh = 0.0
        if self._state is not None:
            self.refresh_from_state(self._state, self._rates)

    def add_header_widgets(self, *widgets: QWidget) -> None:
        """在“逐通道 Spike 视图”标题栏右侧追加控件（例如网格通道选择）。"""
        for widget in widgets:
            self._header_row.insertWidget(self._header_row.count() - 1, widget)

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels = list(channels)
        self._metadata_dirty = True

    def _new_row(self, channel_index: int) -> ChannelSpikeRow:
        row = ChannelSpikeRow(channel_index, self._channels)
        row.channelDoubleClicked.connect(self.channelDoubleClicked.emit)
        row.hide()
        self._container_layout.insertWidget(self._container_layout.count() - 1, row)
        self._row_pool.append(row)
        return row

    def set_channels(self, channels: Sequence[int]) -> None:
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
        self._last_refresh = 0.0

    @property
    def active_channels(self) -> list[int]:
        return list(self._rows.keys())

    def reset_data(self) -> None:
        """清空所有行的波形/散点/单元小窗，保留当前通道列表。"""
        for row in self._row_pool:
            row.set_channel(-1, self._channels)
        self._rows.clear()
        self._metadata_dirty = True
        self.set_channels(list(getattr(self, "_desired_channels", [])))

    def refresh_from_state(
        self, state: UIStateStore, rates: np.ndarray, *, paced: bool = False
    ) -> None:
        self._state, self._rates = state, rates
        if self.dragging:
            return
        now = time.monotonic()
        if not self._rows:
            return
        visible = self._visible_rows()
        if not visible:
            return
        if paced:
            # UI 定时器每次只轮到刷新一行可见通道，把整屏 5~7 行的重绘成本
            # 分摊到多个 tick。否则一次 tick 刷新全部可见行，单元多、发放率
            # 高时单 tick 要 100ms 以上，UI 定时器会被拖到 2~3 FPS。
            index = self._row_cursor % len(visible)
            self._row_cursor = (index + 1) % len(visible)
            ch_idx, row = visible[index]
            if now - row._last_update_t < REFRESH_INTERVAL_S:
                return
            row._last_update_t = now
            rate = float(rates[ch_idx]) if 0 <= ch_idx < rates.size else 0.0
            row.update_from_state(state, rate, self.epoch, self.rate_source)
            return

        if now - self._last_refresh < REFRESH_INTERVAL_S:
            return
        self._last_refresh = now

        for ch_idx, row in visible:
            rate = float(rates[ch_idx]) if 0 <= ch_idx < rates.size else 0.0
            row.update_from_state(state, rate, self.epoch, self.rate_source)

    def _visible_rows(self) -> list[tuple[int, ChannelSpikeRow]]:
        if not self._rows:
            return []
        scroll_y = self._scroll.verticalScrollBar().value()
        viewport_h = max(ROW_HEIGHT, self._scroll.viewport().height())
        pitch = ROW_HEIGHT + self._container_layout.spacing()
        first = max(0, scroll_y // pitch)
        last = min(len(self._rows), (scroll_y + viewport_h) // pitch + 1)
        return list(self._rows.items())[first:last]




