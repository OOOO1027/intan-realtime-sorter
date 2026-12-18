"""双击通道弹出的详情对话框：2D 特征聚类散点图 + 实时 ISI 不应期直方图。"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .state import UIStateStore, format_firing_rate
from .theme import (
    ACCENT_PRIMARY,
    ACCENT_WARNING,
    BG_PLOT,
    BORDER_COLOR,
    PLOT_FG,
    PLOT_MUTED,
    TEXT_MUTED,
    get_unit_color_rgba,
    unit_glyph,
    unit_symbol,
)


class ChannelDetailDialog(QDialog):
    """展示单通道算法无关 2D 特征聚类分布与实时脉冲间隔（ISI）直方图。"""

    def __init__(
        self,
        channel_index: int,
        state: UIStateStore,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._channel_index = channel_index
        self._state = state
        self.display_summary: str | None = None
        self._selected_unit_id: int | None = None  # None 表示全部已分选单元（无则含未分选）

        self.setWindowTitle(f"通道详情分析 — Ch {channel_index:03d}")
        self.resize(920, 480)
        self._setup_ui()
        self.refresh()

    @property
    def channel_index(self) -> int:
        return self._channel_index

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # 顶部信息与筛选栏
        top_bar = QHBoxLayout()
        self.summary_label = QLabel(f"通道 Ch {self._channel_index:03d}")
        self.summary_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        top_bar.addWidget(self.summary_label, stretch=1)

        top_bar.addWidget(QLabel("ISI 目标单元："))
        self.unit_combo = QComboBox()
        self.unit_combo.setToolTip("ISI 是同组相邻两次放电的时间间隔。")
        self.unit_combo.addItem("全部单元", None)
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        top_bar.addWidget(self.unit_combo)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        top_bar.addWidget(close_btn)
        root.addLayout(top_bar)
        self.identity_label = QLabel()
        self.identity_label.setTextFormat(Qt.TextFormat.PlainText)
        self.identity_label.setWordWrap(True)
        self.identity_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.identity_label)

        self.isi_stats_label = QLabel("校准期违规率：— | 实时违规率（< 2 ms）：0.00%")
        self.isi_stats_label.setObjectName("MutedLabel")
        root.addWidget(self.isi_stats_label)

        # 双图并排：2D 特征聚类散点图 + ISI 不应期直方图
        plots_row = QHBoxLayout()
        plots_row.setSpacing(10)

        self.scatter_plot = pg.PlotWidget()
        self.scatter_plot.setBackground(BG_PLOT)
        self.scatter_plot.setTitle("2D 特征空间聚类分布 (feature_coords)", size="11pt")
        self.scatter_plot.setLabel("bottom", "特征维度 1")
        self.scatter_plot.setLabel("left", "特征维度 2")
        self.scatter_plot.showGrid(x=True, y=True, alpha=0.2)
        self.scatter_plot.getAxis("bottom").setPen(pg.mkPen(PLOT_FG))
        self.scatter_plot.getAxis("left").setPen(pg.mkPen(PLOT_FG))

        self.scatter_item = pg.ScatterPlotItem(size=7, pxMode=True)
        self.center_item = pg.ScatterPlotItem(size=15, symbol="+", pxMode=True)
        self.scatter_plot.addItem(self.scatter_item)
        self.scatter_plot.addItem(self.center_item)

        self.no_feature_text = pg.TextItem(
            text="暂无 2D 特征坐标（请先点击「校准分选」或选择带特征投影的分选算法）",
            color=PLOT_MUTED,
            anchor=(0.5, 0.5),
        )
        self.scatter_plot.addItem(self.no_feature_text)
        self.no_feature_text.setPos(0.0, 0.0)
        plots_row.addWidget(self.scatter_plot, stretch=1)

        self.isi_plot = pg.PlotWidget()
        self.isi_plot.setBackground(BG_PLOT)
        self.isi_plot.setTitle("实时脉冲间隔 (ISI) 与 2 ms 不应期直方图", size="11pt")
        self.isi_plot.setLabel("bottom", "脉冲间隔 ISI (ms)")
        self.isi_plot.setLabel("left", "计数")
        self.isi_plot.setXRange(0.0, 50.0, padding=0.02)
        self.isi_plot.showGrid(x=True, y=True, alpha=0.2)
        self.isi_plot.getAxis("bottom").setPen(pg.mkPen(PLOT_FG))
        self.isi_plot.getAxis("left").setPen(pg.mkPen(PLOT_FG))

        self.refractory_region = pg.LinearRegionItem(
            values=(0.0, 2.0),
            movable=False,
            brush=pg.mkBrush(239, 68, 68, 45),
            pen=pg.mkPen(239, 68, 68, 120),
        )
        self.isi_plot.addItem(self.refractory_region)

        self.isi_bars = pg.BarGraphItem(
            x=np.arange(50, dtype=np.float32) + 0.5,
            height=np.zeros(50, dtype=np.float32),
            width=0.82,
            brush=pg.mkBrush(ACCENT_PRIMARY),
            pen=pg.mkPen(BORDER_COLOR, width=0.5),
        )
        self.isi_plot.addItem(self.isi_bars)
        plots_row.addWidget(self.isi_plot, stretch=1)

        root.addLayout(plots_row, stretch=1)

    def _on_unit_changed(self) -> None:
        self._selected_unit_id = self.unit_combo.currentData()
        self.refresh()

    def _sync_unit_combo(self, available_units: list[int]) -> None:
        current_data = self._selected_unit_id
        existing_items = [self.unit_combo.itemData(i) for i in range(self.unit_combo.count())]
        desired_items = [None, *available_units]
        if existing_items == desired_items:
            return
        self.unit_combo.blockSignals(True)
        self.unit_combo.clear()
        self.unit_combo.addItem("全部单元", None)
        for uid in available_units:
            label = "未分选 (Unit 0)" if uid == 0 else f"{unit_glyph(uid)} U{uid}"
            self.unit_combo.addItem(label, uid)
        idx = self.unit_combo.findData(current_data)
        self.unit_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._selected_unit_id = self.unit_combo.currentData()
        self.unit_combo.blockSignals(False)

    def refresh(self) -> None:
        snap = self._state.get_channel_detail_snapshot(self._channel_index)
        self.identity_label.setText(self._state.channel_identity(self._channel_index))
        self.setWindowTitle(f"通道详情分析 — {snap.channel_name} (Ch {snap.channel_index})")

        sorted_units = sorted(
            set(snap.timestamps_by_unit.keys()) | {t.unit_id for t in snap.templates}
        )
        self._sync_unit_combo(sorted_units)

        unit_count = len({t.unit_id for t in snap.templates} | {u for u in sorted_units if u > 0})
        summary = self.display_summary or (
            f"本段发放率 {format_firing_rate(snap.firing_rate_hz)} | {unit_count} 组"
        )
        self.summary_label.setText(f"{snap.channel_name} (Ch {snap.channel_index}) | {summary}")

        # 1. 更新 2D 特征聚类散点图
        spots: list[dict] = []
        for uid, coords in sorted(snap.feature_coords_by_unit.items()):
            color = get_unit_color_rgba(uid)
            brush = pg.mkBrush(*color)
            pen = pg.mkPen(None)
            for pt in coords:
                spots.append(
                    {
                        "pos": (float(pt[0]), float(pt[1])),
                        "brush": brush,
                        "pen": pen,
                        "symbol": unit_symbol(uid),
                    }
                )

        center_spots: list[dict] = []
        for tpl in snap.templates:
            if tpl.feature_center is not None and tpl.feature_center.size >= 2:
                c_rgba = get_unit_color_rgba(tpl.unit_id, 255)
                center_spots.append(
                    {
                        "pos": (float(tpl.feature_center[0]), float(tpl.feature_center[1])),
                        "pen": pg.mkPen(*c_rgba, width=2.2),
                        "brush": pg.mkBrush(*c_rgba),
                    }
                )

        self.scatter_item.setData(spots)
        self.center_item.setData(center_spots)
        self.no_feature_text.setVisible(len(spots) == 0 and len(center_spots) == 0)

        # 2. 更新实时 ISI 直方图与违规率
        # 先在每组、每个连续区间求相邻差，再合并间隔；U0 不属于任意单元。
        selected = self._selected_unit_id
        parts = []
        for uid, ts in snap.timestamps_by_unit.items():
            if (selected is None and uid == 0) or (selected is not None and uid != selected):
                continue
            ts = np.sort(ts)
            for start, end in snap.spans:
                left, right = np.searchsorted(ts, [start, end])
                parts.append(np.diff(ts[left:right]))
        intervals = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        bar_color = (
            get_unit_color_rgba(selected, 220) if selected is not None else (56, 189, 248, 220)
        )
        live_viol = float(np.mean(intervals * 500 < snap.sample_rate_hz)) if intervals.size else 0.0
        fraction = f"{live_viol:.2%}" if intervals.size else "—"
        self.isi_stats_label.setText(
            f"实时违规率（< 2 ms）：{fraction}  ·  当前显示范围内 {len(intervals)} 对间隔"
        )

        if intervals.size:
            isis_ms = intervals * (1000.0 / snap.sample_rate_hz)
            isis_ms = isis_ms[(isis_ms >= 0.0) & (isis_ms <= 50.0)]
            counts, _ = np.histogram(isis_ms, bins=np.linspace(0.0, 50.0, 51))
            max_h = max(5, int(np.max(counts)))
        else:
            counts = np.zeros(50, dtype=np.int64)
            max_h = 5

        self.isi_bars.setOpts(
            height=counts.astype(np.float32),
            brush=pg.mkBrush(*bar_color),
        )
        self.isi_plot.setYRange(0, max_h * 1.15, padding=0.0)
        if live_viol > 0.02:
            self.isi_stats_label.setStyleSheet(f"color: {ACCENT_WARNING}; font-size: 11px;")
        else:
            self.isi_stats_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)



