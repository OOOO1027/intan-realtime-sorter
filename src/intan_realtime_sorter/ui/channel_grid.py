"""右侧上半区：多通道原始 vs 分选对比网格（支持 16/32 通道、分栏/叠加、NaN 合并曲线）。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, Qt, Signal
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
from .state import MAX_DISPLAY_UNITS, UIStateStore, build_nan_joined_curves
from .theme import (
    ACCENT_PRIMARY,
    BG_INPUT,
    RAW_SPIKE_RGBA,
    TEXT_MUTED,
    UNSORTED_NOISE_RGBA,
    get_unit_color_rgba,
)


class ChannelTileWidget(QFrame):
    """单个通道实时分选对比小窗（原始叠加 vs 分选单元彩色波形与粗线模板）。"""

    doubleClicked = Signal(int)

    def __init__(self, channel_index: int = 0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChannelTile")
        self._channel_index = channel_index
        self._channel_name = f"Ch-{channel_index:03d}"
        self._display_mode = "split"  # "split" | "overlay"
        self._threshold_uv = -50.0
        self._last_version = -1
        self._last_rate_text = ""
        self._last_unit_count = -1

        self._x_cache_len = 0
        self._x_axis = np.empty(0, dtype=np.float32)

        self._setup_ui()

    @property
    def channel_index(self) -> int:
        return self._channel_index

    @property
    def display_mode(self) -> str:
        return self._display_mode

    def _setup_ui(self) -> None:
        self.setMinimumHeight(140)
        self.setMinimumWidth(195)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(3)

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
        self._graphics.setBackground(BG_INPUT)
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

        # 未分选/离群噪声（unit_id == 0）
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
                pen=pg.mkPen(get_unit_color_rgba(uid, 130), width=1.0),
                connect="finite",
            )
            w_curve.setZValue(3 + uid)
            self.unit_curves[uid] = w_curve

            t_curve = self.sorted_plot.plot(
                pen=pg.mkPen(get_unit_color_rgba(uid, 255), width=2.6),
            )
            t_curve.setZValue(20 + uid)
            self.template_curves[uid] = t_curve

        self.sorted_thr_line = pg.InfiniteLine(
            pos=self._threshold_uv,
            angle=0,
            pen=pg.mkPen("#F59E0B", width=1.0, style=Qt.PenStyle.DashLine),
        )
        self.sorted_plot.addItem(self.sorted_thr_line)

        layout.addWidget(self._graphics, stretch=1)

    @staticmethod
    def _configure_plot(plot_item: pg.PlotItem, title: str) -> None:
        plot_item.setTitle(title, color=TEXT_MUTED, size="9pt")
        plot_item.hideAxis("bottom")
        plot_item.hideAxis("left")
        plot_item.setMouseEnabled(x=False, y=False)
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        plot_item.setYRange(-260.0, 140.0, padding=0.05)
        plot_item.setXRange(0.0, 2.0, padding=0.02)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._graphics.viewport() and event.type() == QEvent.Type.MouseButtonDblClick:
            self.doubleClicked.emit(self._channel_index)
            return True
        return super().eventFilter(watched, event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt 虚函数命名
        self.doubleClicked.emit(self._channel_index)
        super().mouseDoubleClickEvent(event)

    def set_channel(self, channel_index: int, channel_name: str) -> None:
        if self._channel_index != channel_index or self._channel_name != channel_name:
            self._channel_index = channel_index
            self._channel_name = channel_name
            self._last_version = -1
            self._last_unit_count = -1
            self.title_label.setText(f"{channel_name} (Ch {channel_index})")

    def set_display_mode(self, mode: str) -> None:
        if mode not in ("split", "overlay"):
            raise ValueError(f"不支持的显示模式：{mode}")
        if self._display_mode == mode:
            return
        self._display_mode = mode
        if mode == "split":
            self.raw_plot.setVisible(True)
            self.overlay_raw_curve.setVisible(False)
            self.sorted_plot.setTitle("Sort", color=TEXT_MUTED, size="9pt")
        else:
            self.raw_plot.setVisible(False)
            self.overlay_raw_curve.setVisible(True)
            self.sorted_plot.setTitle("叠加 (原始+Sort)", color=TEXT_MUTED, size="9pt")
        self._last_version = -1

    def set_threshold_uv(self, threshold_uv: float) -> None:
        self._threshold_uv = float(threshold_uv)
        self.raw_thr_line.setValue(self._threshold_uv)
        self.sorted_thr_line.setValue(self._threshold_uv)

    def _get_x_axis(self, n_samples: int, sample_rate_hz: float) -> np.ndarray:
        if n_samples != self._x_cache_len or self._x_axis.size != n_samples:
            self._x_cache_len = n_samples
            self._x_axis = (np.arange(n_samples, dtype=np.float32) * (1000.0 / sample_rate_hz))
        return self._x_axis

    def refresh(self, state: UIStateStore, rate_hz: float) -> None:
        rate_text = f"{rate_hz:.1f} Hz"
        if rate_text != self._last_rate_text:
            self._last_rate_text = rate_text
            self.rate_label.setText(rate_text)

        snap = state.get_channel_snapshot(self._channel_index)
        if snap.unit_count != self._last_unit_count:
            self._last_unit_count = snap.unit_count
            self.unit_badge.setText(f"{snap.unit_count} 单元")
        if snap.version == self._last_version:
            return
        self._last_version = snap.version

        sample_len = 0
        if snap.raw_waveforms:
            sample_len = snap.raw_waveforms[0].shape[0]
        elif snap.templates:
            sample_len = snap.templates[0].mean_waveform_uv.shape[0]

        if sample_len <= 0:
            self.raw_curve.setData([], [])
            self.overlay_raw_curve.setData([], [])
            self.unsorted_curve.setData([], [])
            for curve in self.unit_curves.values():
                curve.setData([], [])
            for t_curve in self.template_curves.values():
                t_curve.setData([], [])
            return

        x_axis = self._get_x_axis(sample_len, snap.sample_rate_hz)

        # 1. 原始波形曲线（split 模式用于左侧 raw_plot，overlay 模式用于底层叠加）
        raw_x, raw_y = build_nan_joined_curves(snap.raw_waveforms, x_axis)
        self.raw_curve.setData(raw_x, raw_y, connect="finite")
        if self._display_mode == "overlay":
            self.overlay_raw_curve.setData(raw_x, raw_y, connect="finite")
        else:
            self.overlay_raw_curve.setData([], [])

        # 2. 未分选/离群片段 (unit_id == 0)
        unsorted_wfs = snap.unit_waveforms.get(0, [])
        if self._display_mode == "overlay" and snap.unit_count == 0:
            # 同框叠加未校准时底层已经画了灰白原始波形，避免重复绘制
            self.unsorted_curve.setData([], [])
        else:
            ux, uy = build_nan_joined_curves(unsorted_wfs, x_axis)
            self.unsorted_curve.setData(ux, uy, connect="finite")

        # 3. 各分选单元波形曲线
        for uid, curve in self.unit_curves.items():
            wfs = snap.unit_waveforms.get(uid, [])
            if wfs:
                cx, cy = build_nan_joined_curves(wfs, x_axis)
                curve.setData(cx, cy, connect="finite")
            else:
                curve.setData([], [])

        # 4. 各分选单元粗线均值模板
        tpl_by_uid = {tpl.unit_id: tpl for tpl in snap.templates}
        for uid, t_curve in self.template_curves.items():
            tpl = tpl_by_uid.get(uid)
            if tpl is not None and tpl.mean_waveform_uv.shape[0] == sample_len:
                t_curve.setData(x_axis, tpl.mean_waveform_uv)
            else:
                t_curve.setData([], [])


class ChannelComparisonGrid(QScrollArea):
    """管理 16 / 32 个 ChannelTileWidget 的可滚动 4 列对比网格。"""

    channelDoubleClicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self._container = QWidget()
        self._grid = QGridLayout(self._container)
        self._grid.setContentsMargins(4, 4, 4, 4)
        self._grid.setSpacing(6)
        self.setWidget(self._container)

        self._tiles: list[ChannelTileWidget] = []
        self._channels_meta: list[ChannelConfig] = []
        self._active_channels: list[int] = list(range(16))
        self._display_mode = "split"
        self._threshold_uv = -50.0
        self._columns = 4

        self.set_channels(self._active_channels)

    @property
    def active_channels(self) -> list[int]:
        return list(self._active_channels)

    @property
    def tile_count(self) -> int:
        return len(self._tiles)

    def set_channels_metadata(self, channels: Sequence[ChannelConfig]) -> None:
        self._channels_meta = list(channels)
        self._sync_tile_labels()

    def set_channels(self, channel_indices: Sequence[int]) -> None:
        self._active_channels = [int(ch) for ch in channel_indices]
        target = len(self._active_channels)

        while len(self._tiles) < target:
            tile = ChannelTileWidget(channel_index=0)
            tile.set_display_mode(self._display_mode)
            tile.set_threshold_uv(self._threshold_uv)
            tile.doubleClicked.connect(self.channelDoubleClicked.emit)
            self._tiles.append(tile)

        for idx, tile in enumerate(self._tiles):
            if idx < target:
                ch_idx = self._active_channels[idx]
                tile.set_channel(ch_idx, self._channel_name(ch_idx))
                tile.setVisible(True)
                self._grid.addWidget(tile, idx // self._columns, idx % self._columns)
            else:
                tile.setVisible(False)
                self._grid.removeWidget(tile)

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        for tile in self._tiles:
            tile.set_display_mode(mode)

    def set_threshold_uv(self, threshold_uv: float) -> None:
        self._threshold_uv = float(threshold_uv)
        for tile in self._tiles:
            tile.set_threshold_uv(self._threshold_uv)

    def refresh_from_state(self, state: UIStateStore, rates_hz: np.ndarray) -> None:
        visible_count = len(self._active_channels)
        for tile in self._tiles[:visible_count]:
            ch = tile.channel_index
            rate = float(rates_hz[ch]) if 0 <= ch < rates_hz.size else 0.0
            tile.refresh(state, rate)

    def _sync_tile_labels(self) -> None:
        for tile in self._tiles[: len(self._active_channels)]:
            ch = tile.channel_index
            tile.set_channel(ch, self._channel_name(ch))

    def _channel_name(self, channel_index: int) -> str:
        if 0 <= channel_index < len(self._channels_meta):
            return self._channels_meta[channel_index].native_name
        return f"Ch-{channel_index:03d}"
