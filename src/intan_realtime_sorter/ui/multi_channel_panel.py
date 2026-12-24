"""多通道展示：左侧全通道统计，右侧每个通道的叠加波形网格（只标通道号）。

这个标签页与「逐通道行视图」和「TDT Snaps」互不联动，是它们的替代视图。
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
from pyqtgraph.functions import arrayToQPolygonF
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .channel_spike_panel import MAX_WAVEFORMS
from .state import UIStateStore
from .theme import BG_PLOT, PLOT_FG, PLOT_MUTED, get_unit_color_rgba

REFRESH_INTERVAL_S = 1.0
# 叠加/积累的 spike 条数沿用逐通道行视图的显示常量，不另设魔法数。
TILE_WAVEFORMS = MAX_WAVEFORMS
# 全通道（128 路）刷新时的取样窗口：取每通道末尾一段并抽样，避免 128×30000
# 个点的 median/percentile 把 UI 线程拖住（实测全量约 4.3 s/次）。
NOISE_WINDOW_SAMPLES = 12000
NOISE_STRIDE = 8
GRID_COLUMNS = 8
GRID_GAP = 3
GRID_MARGIN = 3
# 分页：每页 64 通道（8 列 × 8 行），格子按可用宽高自适应，一页恰好放下。
PAGE_SIZE = 64
PAGE_ROWS = PAGE_SIZE // GRID_COLUMNS

# (key, 显示名)
STAT_SPECS: tuple[tuple[str, str], ...] = (
    ("total_channels", "通道总数"),
    ("valid_channels", "有效通道数"),
    ("abnormal_channels", "异常通道数"),
    ("total_spikes", "全部通道检测到的 Spike 总数"),
    ("global_noise", "全局噪声水平"),
    ("global_amplitude", "全局信号幅值水平"),
)


def _tooltip_html(text: str) -> str:
    """统计项悬停提示用富文本强制黑色字，并保持单行不换行。

    这些 QLabel 自身的文字是灰色/浅色，Qt 的 tooltip 会沿用控件调色板，
    仅靠 QToolTip 的样式表规则改不动文字颜色；富文本里的 color 才会生效。
    但裸的 ``<span>`` 会走 QLabel 富文本布局、被折成多行——用单行表格包住，
    QTipLabel 就会按单行计算尺寸（实测与纯文本提示同宽，不换行）。
    """
    return (
        '<table cellspacing="0" cellpadding="0"><tr>'
        f'<td style="color:#000000; white-space:nowrap;">{text}</td>'
        "</tr></table>"
    )


def _robust_noise_sigma(samples: np.ndarray) -> float:
    """与 worker 相同的稳健噪声 σ 估计（迭代剔除超过 3σ 的样本）。"""
    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    sigma = float(1.4826 * np.median(np.abs(x - med)))
    for _ in range(3):
        if sigma <= 1e-6:
            break
        keep = np.abs(x - med) < 3.0 * sigma
        if int(keep.sum()) < max(64, x.size // 2):
            break
        x = x[keep]
        med = float(np.median(x))
        sigma = float(1.4826 * np.median(np.abs(x - med)))
    return sigma


def _render_tile_image(tile: dict, tile_w: float, tile_h: float) -> "QImage":
    """把单个格子的波形渲染进 QImage（线程安全，可在后台线程调用）。

    用 arrayToQPolygonF 做 C 级缓冲写入，避免逐点 Python 循环。
    按 unit 彩绘只是这里换画笔颜色，几乎零额外开销。
    """
    img = QImage(
        max(1, int(tile_w)), max(1, int(tile_h)), QImage.Format.Format_ARGB32_Premultiplied
    )
    img.fill(QColor("#0E0E0E"))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    font = QFont("Microsoft YaHei", 8)
    p.setFont(font)
    p.setPen(QPen(QColor("#4C4C4C"), 1.0))
    p.drawRect(QRectF(0.5, 0.5, tile_w - 1.0, tile_h - 1.0))
    p.setPen(QColor(PLOT_FG))
    p.drawText(
        QRectF(5.0, 1.0, tile_w - 10.0, 15.0),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        str(tile["channel"]),
    )
    scale = float(tile["scale"])
    waves = tile["waves"]
    gray = tile.get("gray", [])
    usable_w = tile_w - 8.0
    usable_h = tile_h - 21.0
    if (waves or gray) and scale > 0.0 and usable_h > 4.0 and usable_w > 4.0:
        center_y = 17.0 + usable_h * 0.5
        half_h = usable_h * 0.43

        def to_poly(arr: np.ndarray):
            n = int(arr.size)
            if n < 2:
                return None
            xs = np.linspace(4.0, 4.0 + usable_w, n, dtype=np.float64)
            ys = center_y - arr.astype(np.float64) / scale * half_h
            return arrayToQPolygonF(xs, ys)

        # 灰色底层：全部检测到的 spike（更多条），类似逐通道页的 raw 层。
        p.setPen(QPen(QColor(210, 214, 220, 90), 1.0))
        for arr in gray:
            poly = to_poly(arr)
            if poly is not None:
                p.drawPolyline(poly)
        # 彩色聚类层：最近的已归类 spike 叠在上面；离群 U0 保留灰色。
        for arr, unit_id in waves:
            if unit_id <= 0:
                continue
            poly = to_poly(arr)
            if poly is None:
                continue
            p.setPen(QPen(QColor(*get_unit_color_rgba(unit_id, 200)), 1.0))
            p.drawPolyline(poly)
    p.end()
    return img


class _WaveformGridCanvas(QWidget):
    """按 8 列网格显示每个通道的叠加波形（无坐标轴，仅左上角标通道号）。

    每个格子的波形渲染成 QPixmap 缓存，paintEvent 只做 drawPixmap blit。
    生产路径由后台线程渲染 QImage，poll 时转成 QPixmap（set_prebuilt）；
    同步路径（测试/回退）用 set_tiles 现场渲染。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tiles: list[dict] = []
        self._font = QFont("Microsoft YaHei", 8)
        self._cached_width = -1
        self._cached_height = -1
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(160)

    def set_prepared(self, tile_datas: list[dict]) -> None:
        """tile_datas 为已备好的 dict（含 waves/gray/scale），现场渲染成 pixmap。"""
        self._tiles = tile_datas
        self._render_all()
        self.update()

    def set_prebuilt(self, tiles: list[dict]) -> None:
        """tiles 已带 pixmap（后台渲染好），直接缓存，不再现场渲染。"""
        self._tiles = tiles
        self.update()

    @staticmethod
    def _prepare_tile(
        channel: int,
        entries: list[tuple[np.ndarray, int]],
        gray_waves: list[np.ndarray] | None = None,
    ) -> dict:
        waves: list[tuple[np.ndarray, int]] = []
        for waveform, unit_id in entries:
            arr = np.asarray(waveform, dtype=np.float32)
            if arr.size < 2 or not np.isfinite(np.max(np.abs(arr))):
                continue
            waves.append((arr, int(unit_id)))
        gray: list[np.ndarray] = []
        max_abs = 0.0
        source = gray_waves if gray_waves is not None else [a for a, _ in waves]
        for waveform in source:
            arr = np.asarray(waveform, dtype=np.float32)
            if arr.size < 2:
                continue
            peak = float(np.max(np.abs(arr)))
            if not np.isfinite(peak):
                continue
            max_abs = max(max_abs, peak)
            gray.append(arr)
        if max_abs <= 0.0:
            max_abs = 1.0
        return {"channel": int(channel), "waves": waves, "gray": gray, "scale": max_abs}

    def _render_all(self) -> None:
        width, height = self.width(), self.height()
        if width <= 0 or height <= 0 or not self._tiles:
            return
        self._cached_width = int(width)
        self._cached_height = int(height)
        tile_w, tile_h = self._tile_size(width, height)
        for tile in self._tiles:
            if "waves" in tile:
                img = _render_tile_image(tile, tile_w, tile_h)
                tile["pixmap"] = QPixmap.fromImage(img)

    def _tile_size(self, width: int, height: int) -> tuple[float, float]:
        """按可用宽高自适应：8 列 × 8 行恰好铺满一页（无滚动）。"""
        width = max(int(width), GRID_COLUMNS * 24 + 2 * GRID_MARGIN)
        height = max(int(height), PAGE_ROWS * 24 + 2 * GRID_MARGIN)
        tile_w = (width - 2 * GRID_MARGIN - (GRID_COLUMNS - 1) * GRID_GAP) / GRID_COLUMNS
        tile_h = (height - 2 * GRID_MARGIN - (PAGE_ROWS - 1) * GRID_GAP) / PAGE_ROWS
        return tile_w, tile_h

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 回调
        super().resizeEvent(event)
        # 同步路径（有原始波形）才现场重渲染；后台路径靠缩放 blit 过渡。
        if (
            int(self.width()) != self._cached_width
            or int(self.height()) != self._cached_height
        ) and self._tiles and "waves" in self._tiles[0]:
            self._render_all()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 回调
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG_PLOT))
        if not self._tiles:
            painter.setFont(self._font)
            painter.setPen(QColor(PLOT_MUTED))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "暂无波形（连接并开始采集后显示各通道叠加波形）",
            )
            painter.end()
            return
        tile_w, tile_h = self._tile_size(self.width(), self.height())
        for index, tile in enumerate(self._tiles):
            row, col = divmod(index, GRID_COLUMNS)
            left = GRID_MARGIN + col * (tile_w + GRID_GAP)
            top = GRID_MARGIN + row * (tile_h + GRID_GAP)
            pm = tile.get("pixmap")
            if pm is not None and not pm.isNull():
                painter.drawPixmap(
                    QRectF(left, top, tile_w, tile_h),
                    pm,
                    QRectF(0, 0, pm.width(), pm.height()),
                )
        painter.end()


class MultiChannelPanel(QFrame):
    """全通道统计 + 每个通道叠加波形的网格展示。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self.setStyleSheet(
            f"""
            QFrame#PanelCard {{ background-color: {BG_PLOT}; border: none; border-radius: 0px; }}
            QFrame#MultiStatsPanel {{ background-color: {BG_PLOT}; border: none; }}
            QWidget {{ background-color: {BG_PLOT}; color: {PLOT_FG}; }}
            QLabel {{ background: transparent; color: {PLOT_FG}; }}
            QToolTip {{ color: #000000; background-color: #F5F5F5;
                        border: 1px solid #ADADAD; padding: 3px 5px; }}
            QScrollArea {{ background-color: {BG_PLOT}; border: none; }}
            """
        )
        self._last_refresh_t = 0.0
        self._bg_thread: threading.Thread | None = None
        self._bg_state: UIStateStore | None = None
        self._bg_stop = threading.Event()
        self._bg_lock = threading.Lock()
        self._bg_result = None
        self._bg_dirty = False
        self._bg_width = 0
        self._bg_height = 0
        # 分页状态
        self._page = 0
        self._all_tiles: list[dict] = []
        self._total_channels = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("MultiViewPage")
        self.splitter.setChildrenCollapsible(False)

        # ---- 左侧：全通道统计 ----
        stats_panel = QFrame()
        stats_panel.setObjectName("MultiStatsPanel")
        stats_panel.setMinimumWidth(200)
        stats_panel.setMaximumWidth(320)
        stats_layout = QVBoxLayout(stats_panel)
        stats_layout.setContentsMargins(10, 10, 10, 10)
        stats_layout.setSpacing(2)

        title = QLabel("全通道统计")
        title.setWordWrap(True)
        title.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 15px; font-weight: 600;")
        stats_layout.addWidget(title)
        stats_layout.addSpacing(6)

        self.stat_labels: dict[str, QLabel] = {}
        self.stat_values: dict[str, QLabel] = {}
        self.stat_numbers: dict[str, float | int | None] = {}
        for key, text in STAT_SPECS:
            name = QLabel(text)
            name.setWordWrap(True)
            name.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 13px;")
            value = QLabel("—" if key in ("global_noise", "global_amplitude") else "0")
            value.setWordWrap(True)
            value.setStyleSheet(f"color: {PLOT_FG}; font-size: 20px; font-weight: 600;")
            stats_layout.addWidget(name)
            stats_layout.addWidget(value)
            stats_layout.addSpacing(8)
            self.stat_labels[key] = name
            self.stat_values[key] = value
        stats_layout.addStretch(1)

        # ---- 右侧：分页通道网格（每页 64 通道，一页恰好放下） ----
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        self._canvas = _WaveformGridCanvas()
        right_layout.addWidget(self._canvas, stretch=1)

        # 翻页控件置于右下角
        page_bar = QHBoxLayout()
        page_bar.setSpacing(8)
        self._prev_btn = QPushButton("◀ 上一页")
        self._next_btn = QPushButton("下一页 ▶")
        for btn in (self._prev_btn, self._next_btn):
            btn.setStyleSheet(
                f"color: {PLOT_FG}; background-color: #1E1E1E; border: 1px solid #444;"
                " border-radius: 3px; padding: 3px 10px; font-size: 12px;"
            )
        self._page_label = QLabel("第 1 / 1 页 · 通道 0-0")
        self._page_label.setStyleSheet(f"color: {PLOT_MUTED}; font-size: 12px;")
        self._prev_btn.clicked.connect(self._prev_page)
        self._next_btn.clicked.connect(self._next_page)
        page_bar.addStretch(1)
        page_bar.addWidget(self._page_label)
        page_bar.addWidget(self._prev_btn)
        page_bar.addWidget(self._next_btn)
        right_layout.addLayout(page_bar)

        self.splitter.addWidget(stats_panel)
        self.splitter.addWidget(right_widget)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 4)
        self.splitter.setSizes([200, 920])
        root.addWidget(self.splitter, stretch=1)

    # ------------------------------------------------------------------
    def _compute_frame(self, state: UIStateStore):
        """纯数据计算（可在后台线程调用）：统计 + 每通道真实分选波形。

        本页是独立视图：对全部通道一视同仁，不区分激活/非激活。波形与 unit 标签
        来自 worker 里独立运行的真实分选器（跑全部通道），本页只读取结果上色。
        """
        status = state.get_status_snapshot()
        total_channels = int(status.total_channels)
        tile_datas: list[dict] = []
        noises: list[float] = []
        amplitudes: list[float] = []
        for ch in range(total_channels):
            samples = state.get_channel_trace_snapshot(ch, max_points=1_000_000_000).samples_uv
            if samples.size == 0:
                tile_datas.append({"channel": ch, "waves": [], "gray": [], "scale": 1.0})
                continue
            sub = samples[-NOISE_WINDOW_SAMPLES::NOISE_STRIDE]
            noises.append(_robust_noise_sigma(sub))
            amplitudes.append(float(np.percentile(np.abs(sub), 99.0)))
            snips = state.get_channel_labeled_waveforms(ch)  # [(波形, 真实 unit_id)]
            disp = snips[-TILE_WAVEFORMS:]
            gray = [w for w, _uid in disp]
            tile_datas.append(_WaveformGridCanvas._prepare_tile(ch, disp, gray))
        return tile_datas, noises, amplitudes, int(state.get_total_spike_count()), total_channels

    def refresh_from_state(self, state: UIStateStore, now: float | None = None) -> None:
        current = time.monotonic() if now is None else float(now)
        if current - self._last_refresh_t < REFRESH_INTERVAL_S:
            return
        self._last_refresh_t = current
        tile_datas, noises, amplitudes, total_spikes, total_channels = self._compute_frame(state)
        self._all_tiles = tile_datas
        self._total_channels = total_channels
        self._update_stats(total_channels, noises, amplitudes, total_spikes)
        self._show_page()

    def _total_pages(self) -> int:
        return max(1, math.ceil(self._total_channels / PAGE_SIZE))

    def _show_page(self) -> None:
        pages = self._total_pages()
        self._page = max(0, min(self._page, pages - 1))
        start = self._page * PAGE_SIZE
        page_tiles = self._all_tiles[start:start + PAGE_SIZE]
        self._canvas.set_prepared(page_tiles)
        end = min(start + PAGE_SIZE, self._total_channels)
        self._page_label.setText(
            f"第 {self._page + 1} / {pages} 页 · 通道 {start}-{max(start, end - 1)}"
        )
        self._prev_btn.setEnabled(self._page > 0)
        self._next_btn.setEnabled(self._page < pages - 1)

    def _prev_page(self) -> None:
        if self._page > 0:
            self._page -= 1
            self._show_page()

    def _next_page(self) -> None:
        if self._page < self._total_pages() - 1:
            self._page += 1
            self._show_page()

    # ---- 后台渲染：把重活移出 UI 线程，保住刷新率 ----
    def ensure_background(self, state: UIStateStore) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._bg_state = state
        self._bg_stop.clear()
        self._bg_thread = threading.Thread(
            target=self._bg_loop, name="MultiChannelRender", daemon=True
        )
        self._bg_thread.start()

    def stop_background(self) -> None:
        self._bg_stop.set()
        t = self._bg_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._bg_thread = None

    def _bg_loop(self) -> None:
        while not self._bg_stop.is_set():
            t0 = time.monotonic()
            state = self._bg_state
            if state is None:
                self._bg_stop.wait(0.1)
                continue
            try:
                # 后台只做重活（全通道 trace 读取/统计/取波形），渲染当前页放到 UI 线程。
                tile_datas, noises, amps, spikes, total = self._compute_frame(state)
                with self._bg_lock:
                    self._bg_result = (tile_datas, noises, amps, spikes, total)
                    self._bg_dirty = True
            except Exception:
                pass
            elapsed = time.monotonic() - t0
            self._bg_stop.wait(max(0.05, REFRESH_INTERVAL_S - elapsed))

    def poll(self) -> None:
        """UI 线程调用：取后台算好的数据，渲染当前页 64 格（开销小）。"""
        with self._bg_lock:
            if not self._bg_dirty:
                return
            result = self._bg_result
            self._bg_dirty = False
        if result is None:
            return
        tile_datas, noises, amps, spikes, total = result
        self._all_tiles = tile_datas
        self._total_channels = total
        self._update_stats(total, noises, amps, spikes)
        self._show_page()

    def _set_stat(self, key: str, text: str, number: float | int | None) -> None:
        self.stat_values[key].setText(text)
        self.stat_numbers[key] = number

    def _update_stats(
        self,
        total_channels: int,
        noises: list[float],
        amplitudes: list[float],
        total_spikes: int,
    ) -> None:
        median_noise = float(np.median(noises)) if noises else None
        median_amp = float(np.median(amplitudes)) if amplitudes else None
        if median_noise is not None and median_noise > 1e-9 and len(noises) >= 2:
            abnormal = sum(
                1
                for sigma in noises
                if sigma <= 0.0 or sigma > 3.0 * median_noise or sigma < 0.25 * median_noise
            )
        else:
            abnormal = 0

        self._set_stat("total_channels", str(total_channels), total_channels)
        self._set_stat("valid_channels", str(len(noises)), len(noises))
        self._set_stat("abnormal_channels", str(abnormal), abnormal)
        self._set_stat("total_spikes", f"{total_spikes:,}", total_spikes)
        self._set_stat(
            "global_noise",
            "—" if median_noise is None else f"{median_noise:.1f} µV",
            median_noise,
        )
        self._set_stat(
            "global_amplitude",
            "—" if median_amp is None else f"{median_amp:.1f} µV",
            median_amp,
        )
        # 说明同时挂在名称和数值上：鼠标悬停到任意一处都能看到
        noise_tip = _tooltip_html(
            "全部通道的连续波形稳健噪声 σ（迭代 MAD 估计）的中位数"
        )
        amp_tip = _tooltip_html(
            "全部通道 |波形| 的 99 分位幅值取中位数"
        )
        for widget in (
            self.stat_labels["global_noise"],
            self.stat_values["global_noise"],
        ):
            widget.setToolTip(noise_tip)
        for widget in (
            self.stat_labels["global_amplitude"],
            self.stat_values["global_amplitude"],
        ):
            widget.setToolTip(amp_tip)
        valid_tip = _tooltip_html("有效通道：全部采集通道中有连续波形数据的通道")
        abnormal_tip = _tooltip_html(
            "异常通道：噪声 σ 超过全局中位数 3 倍、低于中位数 1/4 或为 0 的有效通道"
        )
        spike_tip = _tooltip_html("全部通道自连接/清除数据以来累计检测到的 Spike 事件数")
        for key, tip in (
            ("valid_channels", valid_tip),
            ("abnormal_channels", abnormal_tip),
            ("total_spikes", spike_tip),
        ):
            self.stat_labels[key].setToolTip(tip)
            self.stat_values[key].setToolTip(tip)
