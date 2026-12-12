"""原始波形与分选结果对比，支持 16、32 和 64 通道。"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.types import ChannelConfig
from .compact_grid import CompactChannelCanvas
from .state import MAX_DISPLAY_UNITS, UIStateStore, build_nan_joined_curves
from .theme import (
    ACCENT_PRIMARY,
    BG_PLOT,
    RAW_SPIKE_RGBA,
    TEXT_MUTED,
    UNSORTED_NOISE_RGBA,
    get_unit_color_rgba,
)

MAX_RENDER_WAVEFORMS = 48


class ChannelTileWidget(QFrame):
    """单个通道实时分选对比小窗（支持原始 vs Sort 分栏、TDT 单格、同框叠加与点击聚焦）。"""

    clicked = Signal(int)
    doubleClicked = Signal(int)

    def __init__(self, channel_index: int = 0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChannelTile")
        self.setProperty("selected", False)
        self._channel_index = channel_index
        self._channel_name = f"Ch-{channel_index:03d}"
        self._display_mode = "split"  # "split" | "tdt" | "overlay"
        self._threshold_uv = -50.0
        self._y_scale: str | float = "auto"
        self._auto_y_bounds: tuple[float, float] | None = None
        self._show_unsorted_in_sort = False
        self._is_calibrated = False
        self._max_render_waveforms = MAX_RENDER_WAVEFORMS
        self._last_version = -1
        self._last_rate_text = ""
        self._last_unit_count = -1
        self._auto_y_updates = 0
        self._last_auto_y_t = 0.0

        self._x_cache_len = 0
        self._x_cache_sr = 0.0
        self._x_axis = np.empty(0, dtype=np.float32)
        self._curve_nonempty: dict[str, bool] = {}

        self._setup_ui()

    @property
    def channel_index(self) -> int:
        return self._channel_index

    @property
    def display_mode(self) -> str:
        return self._display_mode

    @property
    def current_y_range(self) -> tuple[float, float]:
        y_rng = self.sorted_plot.viewRange()[1]
        return float(y_rng[0]), float(y_rng[1])

    def _setup_ui(self) -> None:
        self.setMinimumHeight(138)
        self.setMinimumWidth(195)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.title_label = QLabel(f"{self._channel_name} (Ch {self._channel_index})")
        self.title_label.setStyleSheet("font-weight: 600; font-size: 11px;")
        self.rate_label = QLabel("0.0 Hz")
        self.rate_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self.unit_badge = QLabel("0 单元")
        self.unit_badge.setStyleSheet(
            f"color: {ACCENT_PRIMARY}; font-size: 11px; font-weight: 600;"
        )
        header.addWidget(self.title_label)
        header.addStretch(1)
        header.addWidget(self.rate_label)
        header.addWidget(self.unit_badge)
        layout.addLayout(header)

        self._graphics = pg.GraphicsLayoutWidget()
        self._graphics.setBackground(BG_PLOT)
        self._graphics.ci.setContentsMargins(2, 2, 2, 2)
        self._graphics.ci.setSpacing(4)
        self._graphics.viewport().installEventFilter(self)

        self.raw_plot = self._graphics.addPlot(row=0, col=0)
        self.sorted_plot = self._graphics.addPlot(row=0, col=1)
        self._configure_plot(self.raw_plot, "原始")
        self._configure_plot(self.sorted_plot, "Sort")

        # 原始波形单曲线（NaN 分隔）
        self.raw_curve = self.raw_plot.plot(
            pen=pg.mkPen(RAW_SPIKE_RGBA, width=1.0),
            connect="finite",
        )
        self.raw_thr_line = pg.InfiniteLine(
            pos=self._threshold_uv,
            angle=0,
            pen=pg.mkPen("#F59E0B", width=1.0, style=Qt.PenStyle.DashLine),
        )
        self.raw_plot.addItem(self.raw_thr_line)

        # 同框叠加模式下用于显示在底层的原始波形曲线
        self.overlay_raw_curve = self.sorted_plot.plot(
            pen=pg.mkPen(RAW_SPIKE_RGBA, width=0.9),
            connect="finite",
        )
        self.overlay_raw_curve.setVisible(False)
        self.overlay_raw_curve.setZValue(1)

        # 未分选/离群噪声（unit_id == 0，默认隐藏以突出干净的 Sort 结果）
        self.unsorted_curve = self.sorted_plot.plot(
            pen=pg.mkPen(UNSORTED_NOISE_RGBA, width=1.0),
            connect="finite",
        )
        self.unsorted_curve.setZValue(2)

        # 预分配各分选单元波形曲线与粗线均值模板曲线
        self.unit_curves: dict[int, pg.PlotDataItem] = {}
        self.template_curves: dict[int, pg.PlotDataItem] = {}
        for uid in range(1, MAX_DISPLAY_UNITS + 1):
            w_curve = self.sorted_plot.plot(
                pen=pg.mkPen(get_unit_color_rgba(uid, 165), width=1.0),
                connect="finite",
            )
            w_curve.setZValue(3 + uid)
            self.unit_curves[uid] = w_curve

            t_curve = self.sorted_plot.plot(
                pen=pg.mkPen("#FFFFFF", width=2.0),
            )
            t_curve.setZValue(20 + uid)
            self.template_curves[uid] = t_curve

        self.sorted_thr_line = pg.InfiniteLine(
            pos=self._threshold_uv,
            angle=0,
            pen=pg.mkPen("#F59E0B", width=1.0, style=Qt.PenStyle.DashLine),
        )
        self.sorted_plot.addItem(self.sorted_thr_line)

        self._empty_sort_text = pg.TextItem(
            text="待校准",
            color=TEXT_MUTED,
            anchor=(0.5, 0.5),
        )
        self._empty_sort_text.setPos(1.0, 0.0)
        self.sorted_plot.addItem(self._empty_sort_text)

        self._apply_y_range(-100.0, 80.0)
        layout.addWidget(self._graphics, stretch=1)

    @staticmethod
    def _configure_plot(plot_item: pg.PlotItem, title: str) -> None:
        plot_item.setTitle(title, color=TEXT_MUTED, size="9pt")
        plot_item.hideAxis("bottom")
        plot_item.hideAxis("left")
        plot_item.setMouseEnabled(x=False, y=False)
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        plot_item.setXRange(0.0, 2.0, padding=0.02)

    def _apply_y_range(self, y_min: float, y_max: float) -> None:
        self.raw_plot.setYRange(y_min, y_max, padding=0.05)
        self.sorted_plot.setYRange(y_min, y_max, padding=0.05)

    def _set_curve_data(
        self, key: str, curve: pg.PlotDataItem, x: np.ndarray | list, y: np.ndarray | list, **kw
    ) -> None:
        is_empty = len(x) == 0
        if is_empty:
            if self._curve_nonempty.get(key, False):
                curve.setData([], [])
                self._curve_nonempty[key] = False
            return
        curve.setData(x, y, **kw)
        self._curve_nonempty[key] = True

    def set_selected(self, selected: bool) -> None:
        flag = bool(selected)
        if bool(self.property("selected")) != flag:
            self.setProperty("selected", flag)
            self.style().unpolish(self)
            self.style().polish(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._graphics.viewport():
            if event.type() == QEvent.Type.MouseButtonPress:
                self.clicked.emit(self._channel_index)
            elif event.type() == QEvent.Type.MouseButtonDblClick:
                self.doubleClicked.emit(self._channel_index)
                return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.clicked.emit(self._channel_index)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt 虚函数命名
        self.doubleClicked.emit(self._channel_index)
        super().mouseDoubleClickEvent(event)

    def set_channel(self, channel_index: int, channel_name: str) -> None:
        if self._channel_index != channel_index or self._channel_name != channel_name:
            self._channel_index = channel_index
            self._channel_name = channel_name
            self._last_version = -1
            self._last_unit_count = -1
            self._auto_y_bounds = None
            self._auto_y_updates = 0
            self._last_auto_y_t = 0.0
            self.title_label.setText(f"{channel_name} (Ch {channel_index})")

    def set_display_mode(self, mode: str) -> None:
        if mode not in ("split", "tdt", "overlay"):
            raise ValueError(f"不支持的显示模式：{mode}")
        if self._display_mode == mode:
            return
        self._display_mode = mode
        if mode == "split":
            self.raw_plot.setVisible(True)
            self.overlay_raw_curve.setVisible(False)
            self.sorted_plot.setTitle("Sort", color=TEXT_MUTED, size="9pt")
        elif mode == "tdt":
            self.raw_plot.setVisible(False)
            self.overlay_raw_curve.setVisible(False)
            self.sorted_plot.setTitle("TDT Sort", color=TEXT_MUTED, size="9pt")
        else:
            self.raw_plot.setVisible(False)
            self.overlay_raw_curve.setVisible(True)
            self.sorted_plot.setTitle("叠加 (原始+Sort)", color=TEXT_MUTED, size="9pt")
        self._last_version = -1

    def set_show_unsorted_in_sort(self, show: bool) -> None:
        flag = bool(show)
        if self._show_unsorted_in_sort != flag:
            self._show_unsorted_in_sort = flag
            self._last_version = -1

    def set_calibrated(self, is_calibrated: bool) -> None:
        flag = bool(is_calibrated)
        if self._is_calibrated != flag:
            self._is_calibrated = flag
            self._empty_sort_text.setText("无单元" if flag else "待校准")

    def set_max_render_waveforms(self, limit: int) -> None:
        self._max_render_waveforms = max(8, int(limit))

    def set_threshold_uv(self, threshold_uv: float) -> None:
        self._threshold_uv = float(threshold_uv)
        self.raw_thr_line.setValue(self._threshold_uv)
        self.sorted_thr_line.setValue(self._threshold_uv)
        if self._y_scale == "auto" and self._auto_y_bounds is not None:
            neg_b, pos_b = self._auto_y_bounds
            min_needed = abs(self._threshold_uv) * 1.25
            if min_needed > neg_b:
                self._auto_y_bounds = (min_needed, pos_b)
                self._apply_y_range(-min_needed, pos_b)

    def set_y_scale(self, y_scale: str | float) -> None:
        self._y_scale = y_scale
        self._auto_y_bounds = None
        self._auto_y_updates = 0
        self._last_auto_y_t = 0.0
        if y_scale == "classic":
            self._apply_y_range(-260.0, 140.0)
        elif isinstance(y_scale, (int, float)):
            bound = max(20.0, abs(float(y_scale)))
            self._apply_y_range(-bound, bound)
        else:
            neg_b = max(80.0, abs(self._threshold_uv) * 1.4)
            self._apply_y_range(-neg_b, 65.0)
        self._last_version = -1

    def _update_auto_y_range(self, render_wfs: Sequence[np.ndarray]) -> None:
        if self._y_scale != "auto" or not render_wfs:
            return
        now = time.monotonic()
        if self._auto_y_updates >= 3 and (now - self._last_auto_y_t) < 0.5:
            return
        self._auto_y_updates += 1
        self._last_auto_y_t = now
        mat = np.vstack(render_wfs)
        neg_p = max(60.0, float(-np.percentile(mat, 2)) * 1.25, abs(self._threshold_uv) * 1.35)
        pos_p = max(45.0, float(np.percentile(mat, 98)) * 1.35)
        if self._auto_y_bounds is None:
            self._auto_y_bounds = (neg_p, pos_p)
            self._apply_y_range(-neg_p, pos_p)
            return
        cur_neg, cur_pos = self._auto_y_bounds
        if (
            abs(neg_p - cur_neg) / max(cur_neg, 1.0) > 0.15
            or abs(pos_p - cur_pos) / max(cur_pos, 1.0) > 0.15
        ):
            self._auto_y_bounds = (neg_p, pos_p)
            self._apply_y_range(-neg_p, pos_p)

    def _get_x_axis(self, n_samples: int, sample_rate_hz: float) -> np.ndarray:
        if (
            n_samples != self._x_cache_len
            or sample_rate_hz != self._x_cache_sr
            or self._x_axis.size != n_samples
        ):
            self._x_cache_len = n_samples
            self._x_cache_sr = sample_rate_hz
            self._x_axis = np.arange(n_samples, dtype=np.float32) * (1000.0 / sample_rate_hz)
            x_max = max(1.0, float(self._x_axis[-1]))
            self.raw_plot.setXRange(0.0, x_max, padding=0.02)
            self.sorted_plot.setXRange(0.0, x_max, padding=0.02)
            self._empty_sort_text.setPos(x_max * 0.5, 0.0)
        return self._x_axis

    def refresh_header_only(
        self, state: UIStateStore, rate_hz: float, unit_count: int | None = None
    ) -> None:
        """仅更新标题栏速率与单元数徽标（低开销）。"""
        rate_text = f"{rate_hz:.1f} Hz"
        if rate_text != self._last_rate_text:
            self._last_rate_text = rate_text
            self.rate_label.setText(rate_text)

        if unit_count is None:
            _, unit_count = state.get_channel_version_and_unit_count(self._channel_index)
        if unit_count != self._last_unit_count:
            self._last_unit_count = unit_count
            self.unit_badge.setText(f"{unit_count} 单元")

    def refresh(self, state: UIStateStore, rate_hz: float) -> bool:
        """刷新标题与曲线；若版本号未变返回 False，否则完成重绘并返回 True。"""
        rate_text = f"{rate_hz:.1f} Hz"
        if rate_text != self._last_rate_text:
            self._last_rate_text = rate_text
            self.rate_label.setText(rate_text)

        version, unit_count = state.get_channel_version_and_unit_count(self._channel_index)
        if unit_count != self._last_unit_count:
            self._last_unit_count = unit_count
            self.unit_badge.setText(f"{unit_count} 单元")
        if version == self._last_version:
            return False

        snap = state.get_channel_snapshot(self._channel_index)
        if snap.unit_count != self._last_unit_count:
            self._last_unit_count = snap.unit_count
            self.unit_badge.setText(f"{snap.unit_count} 单元")
        if snap.version == self._last_version:
            return False
        self._last_version = snap.version

        sample_len = 0
        if snap.raw_waveforms:
            sample_len = snap.raw_waveforms[0].shape[0]
        elif snap.templates:
            sample_len = snap.templates[0].mean_waveform_uv.shape[0]

        if sample_len <= 0:
            self._set_curve_data("raw", self.raw_curve, [], [])
            self._set_curve_data("overlay_raw", self.overlay_raw_curve, [], [])
            self._set_curve_data("unsorted", self.unsorted_curve, [], [])
            for uid, curve in self.unit_curves.items():
                self._set_curve_data(f"unit_{uid}", curve, [], [])
            for uid, t_curve in self.template_curves.items():
                self._set_curve_data(f"tpl_{uid}", t_curve, [], [])
            self._empty_sort_text.setVisible(
                snap.unit_count == 0 and not self._show_unsorted_in_sort
            )
            return True

        x_axis = self._get_x_axis(sample_len, snap.sample_rate_hz)
        max_wf = self._max_render_waveforms
        render_raw = snap.raw_waveforms[-max_wf:]
        self._update_auto_y_range(render_raw)

        # 1. 原始波形曲线（split 模式更新 raw_plot，overlay 模式只更新底层，tdt 模式隐藏）
        raw_x, raw_y = build_nan_joined_curves(render_raw, x_axis)
        if self._display_mode == "split":
            self._set_curve_data("raw", self.raw_curve, raw_x, raw_y, connect="finite")
            self._set_curve_data("overlay_raw", self.overlay_raw_curve, [], [])
        elif self._display_mode == "overlay":
            self._set_curve_data(
                "overlay_raw", self.overlay_raw_curve, raw_x, raw_y, connect="finite"
            )
        else:
            self._set_curve_data("overlay_raw", self.overlay_raw_curve, [], [])

        # 2. 未分选/离群片段 (unit_id == 0)：仅当显式勾选显示离群时才画入 Sort 图
        if self._show_unsorted_in_sort and not (
            self._display_mode == "overlay" and snap.unit_count == 0
        ):
            unsorted_wfs = snap.unit_waveforms.get(0, [])[-max_wf:]
            ux, uy = build_nan_joined_curves(unsorted_wfs, x_axis)
            self._set_curve_data("unsorted", self.unsorted_curve, ux, uy, connect="finite")
        else:
            self._set_curve_data("unsorted", self.unsorted_curve, [], [])

        # 3. 各分选单元波形曲线
        has_sorted_traces = False
        for uid, curve in self.unit_curves.items():
            wfs = snap.unit_waveforms.get(uid, [])[-max_wf:]
            if wfs:
                has_sorted_traces = True
                cx, cy = build_nan_joined_curves(wfs, x_axis)
                self._set_curve_data(f"unit_{uid}", curve, cx, cy, connect="finite")
            else:
                self._set_curve_data(f"unit_{uid}", curve, [], [])

        # 4. 各分选单元粗线均值模板
        tpl_by_uid = {tpl.unit_id: tpl for tpl in snap.templates}
        for uid, t_curve in self.template_curves.items():
            tpl = tpl_by_uid.get(uid)
            if tpl is not None and tpl.mean_waveform_uv.shape[0] == sample_len:
                has_sorted_traces = True
                self._set_curve_data(f"tpl_{uid}", t_curve, x_axis, tpl.mean_waveform_uv)
            else:
                self._set_curve_data(f"tpl_{uid}", t_curve, [], [])

        self._empty_sort_text.setVisible(
            not has_sorted_traces
            and not self._show_unsorted_in_sort
            and self._display_mode != "overlay"
        )
        return True


class ChannelComparisonGrid(QScrollArea):
    """默认使用四列滚动网格，超过 32 通道时切换为同屏紧凑波形画布。"""

    channelSelected = Signal(int)
    channelDoubleClicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self._container = QWidget()
        self._grid = QGridLayout(self._container)
        self._grid.setContentsMargins(4, 4, 4, 4)
        self._grid.setSpacing(6)
        self.setWidget(self._container)

        self._compact = CompactChannelCanvas(self._container)
        self._compact.clicked.connect(self._on_tile_clicked)
        self._compact.doubleClicked.connect(self.channelDoubleClicked.emit)
        self._tiles: list[ChannelTileWidget] = []
        self._channels_meta: list[ChannelConfig] = []
        self._active_channels: list[int] = list(range(16))
        self._selected_channel: int = 0
        self._display_mode = "split"
        self._threshold_uv = -50.0
        self._y_scale: str | float = "auto"
        self._show_unsorted_in_sort = False
        self._is_calibrated = False
        self._columns = 4
        self._rr_cursor = 0
        self._last_state: UIStateStore | None = None
        self._last_rates: np.ndarray | None = None
        self._last_unit_counts: Mapping[int, int] | None = None

        self.verticalScrollBar().valueChanged.connect(self._on_viewport_changed)
        self.horizontalScrollBar().valueChanged.connect(self._on_viewport_changed)

        self.set_channels(self._active_channels)

    @property
    def active_channels(self) -> list[int]:
        return list(self._active_channels)

    @property
    def tile_count(self) -> int:
        return len(self._tiles)

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels_meta = list(channels)
        if len(self._active_channels) > 32:
            self._sync_compact_labels()
        else:
            self._sync_tile_labels()

    def set_channels(self, channel_indices: Sequence[int]) -> None:
        self._active_channels = [int(ch) for ch in channel_indices]
        self._rr_cursor = 0
        target = len(self._active_channels)
        if target > 32:
            for tile in self._tiles:
                tile.hide()
                self._grid.removeWidget(tile)
            self._sync_compact_labels()
            self._grid.addWidget(self._compact, 0, 0)
            self._compact.show()
            return

        if not self._compact.isHidden():
            self._compact.hide()
            self._compact.set_channels([], [])
            self._grid.removeWidget(self._compact)

        while len(self._tiles) < target:
            tile = ChannelTileWidget(channel_index=0)
            tile.set_display_mode(self._display_mode)
            tile.set_threshold_uv(self._threshold_uv)
            tile.set_y_scale(self._y_scale)
            tile.set_show_unsorted_in_sort(self._show_unsorted_in_sort)
            tile.set_calibrated(self._is_calibrated)
            tile.clicked.connect(self._on_tile_clicked)
            tile.doubleClicked.connect(self.channelDoubleClicked.emit)
            self._tiles.append(tile)

        per_tile_limit = 32 if target > 16 else MAX_RENDER_WAVEFORMS
        for idx, tile in enumerate(self._tiles):
            tile.set_max_render_waveforms(per_tile_limit)
            if idx < target:
                ch_idx = self._active_channels[idx]
                tile.set_channel(ch_idx, self._channel_name(ch_idx))
                tile.set_selected(ch_idx == self._selected_channel)
                tile.setVisible(True)
                self._grid.addWidget(tile, idx // self._columns, idx % self._columns)
            else:
                tile.set_selected(False)
                tile.setVisible(False)
                self._grid.removeWidget(tile)

    def _on_tile_clicked(self, channel_index: int) -> None:
        self.set_selected_channel(channel_index)
        self.channelSelected.emit(channel_index)

    def set_selected_channel(self, channel_index: int) -> None:
        self._selected_channel = int(channel_index)
        self._compact.selected = self._selected_channel
        self._compact.update()
        if len(self._active_channels) > 32:
            return
        for tile in self._tiles[: len(self._active_channels)]:
            tile.set_selected(tile.channel_index == self._selected_channel)

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        self._compact.mode = self._display_mode
        self._compact.update()
        for tile in self._tiles:
            tile.set_display_mode(mode)

    def set_show_unsorted_in_sort(self, show: bool) -> None:
        self._show_unsorted_in_sort = bool(show)
        self._compact.show_unsorted = self._show_unsorted_in_sort
        self._compact.update()
        for tile in self._tiles:
            tile.set_show_unsorted_in_sort(self._show_unsorted_in_sort)

    def set_threshold_uv(self, threshold_uv: float) -> None:
        self._threshold_uv = float(threshold_uv)
        self._compact.threshold_uv = self._threshold_uv
        self._compact.update()
        for tile in self._tiles:
            tile.set_threshold_uv(self._threshold_uv)

    def set_y_scale(self, y_scale: str | float) -> None:
        self._y_scale = y_scale
        self._compact.y_scale = self._y_scale
        self._compact.update()
        for tile in self._tiles:
            tile.set_y_scale(y_scale)

    def set_calibrated(self, is_calibrated: bool) -> None:
        flag = bool(is_calibrated)
        if self._is_calibrated != flag:
            self._is_calibrated = flag
            self._compact.calibrated = self._is_calibrated
            self._compact.update()
            for tile in self._tiles:
                tile.set_calibrated(flag)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._on_viewport_changed()

    def _on_viewport_changed(self, *_args) -> None:
        if self._last_state is not None and self._last_rates is not None:
            self.refresh_from_state(
                self._last_state, self._last_rates, unit_counts=self._last_unit_counts
            )

    def _visible_viewport_rect(self) -> QRect | None:
        if (
            not self.isVisible()
            or self.viewport().width() <= 0
            or self.viewport().height() <= 0
            or self._container.height() <= 0
        ):
            return None
        top_left = self._container.mapFrom(self.viewport(), QPoint(0, 0))
        return QRect(top_left, self.viewport().size())

    @staticmethod
    def _is_tile_visible_in_viewport(tile: ChannelTileWidget, vis_rect: QRect | None) -> bool:
        if vis_rect is None:
            return True
        geom = tile.geometry()
        if geom.isEmpty():
            return True
        return vis_rect.intersects(geom)

    def refresh_from_state(
        self,
        state: UIStateStore,
        rates_hz: np.ndarray,
        unit_counts: Mapping[int, int] | None = None,
    ) -> None:
        self._last_state = state
        self._last_rates = rates_hz
        self._last_unit_counts = unit_counts

        visible_count = len(self._active_channels)
        if visible_count == 0:
            return
        if visible_count > 32:
            self._compact.refresh(state, rates_hz)
            return

        vis_rect = self._visible_viewport_rect()
        visible_indices = [
            i
            for i in range(visible_count)
            if self._is_tile_visible_in_viewport(self._tiles[i], vis_rect)
        ]
        if not visible_indices:
            return

        # 仅刷新滚入当前视口的小窗（跳过视口外 16 路），并在 32 通道下保持适度轮询上限
        max_dirty = 12 if visible_count > 16 else len(visible_indices)
        repainted = 0
        n_vis = len(visible_indices)
        start_pos = self._rr_cursor % n_vis
        for offset in range(n_vis):
            vis_pos = (start_pos + offset) % n_vis
            idx = visible_indices[vis_pos]
            tile = self._tiles[idx]
            ch = tile.channel_index
            rate = float(rates_hz[ch]) if 0 <= ch < rates_hz.size else 0.0
            if repainted < max_dirty:
                if tile.refresh(state, rate):
                    repainted += 1
                    self._rr_cursor = (vis_pos + 1) % n_vis
            else:
                u_cnt = unit_counts.get(ch, 0) if unit_counts is not None else None
                tile.refresh_header_only(state, rate, unit_count=u_cnt)

    def _sync_compact_labels(self) -> None:
        self._compact.set_channels(
            self._active_channels, [self._channel_name(ch) for ch in self._active_channels]
        )

    def _sync_tile_labels(self) -> None:
        for tile in self._tiles[: len(self._active_channels)]:
            ch = tile.channel_index
            tile.set_channel(ch, self._channel_name(ch))

    def _channel_name(self, channel_index: int) -> str:
        if 0 <= channel_index < len(self._channels_meta):
            return self._channels_meta[channel_index].native_name
        return f"Ch-{channel_index:03d}"
