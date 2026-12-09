"""深色高对比度电生理界面配色方案、颜色表与 Qt 样式表。"""

from __future__ import annotations

import numpy as np

BG_DARK = "#0D1117"
BG_PANEL = "#151B23"
BG_CARD = "#1B232E"
BG_INPUT = "#0F141C"
BG_PLOT = "#000000"
BORDER_COLOR = "#2A3444"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#8B949E"
ACCENT_PRIMARY = "#00E5FF"
ACCENT_SUCCESS = "#22C55E"
ACCENT_WARNING = "#F59E0B"
ACCENT_DANGER = "#EF4444"

RAW_SPIKE_RGBA: tuple[int, int, int, int] = (226, 232, 240, 120)
UNSORTED_NOISE_RGBA: tuple[int, int, int, int] = (148, 163, 184, 95)

# TDT Synapse 风格高饱和霓虹配色：黄 / 红 / 青 / 绿 / 粉 / 橙 / 紫 / 青绿
UNIT_COLORS: tuple[str, ...] = (
    "#FACC15",
    "#FF3B30",
    "#00E5FF",
    "#4ADE80",
    "#F472B6",
    "#FB923C",
    "#C084FC",
    "#2DD4BF",
)


def get_unit_color_hex(unit_id: int) -> str:
    """根据神经元编号返回高对比度十六进制颜色字符串。"""
    if unit_id <= 0:
        return "#94A3B8"
    return UNIT_COLORS[(unit_id - 1) % len(UNIT_COLORS)]


def get_unit_color_rgba(unit_id: int, alpha: int = 255) -> tuple[int, int, int, int]:
    """根据神经元编号返回 RGBA 元组（0-255）。"""
    if unit_id <= 0:
        return (148, 163, 184, alpha)
    hex_str = get_unit_color_hex(unit_id).lstrip("#")
    r = int(hex_str[0:2], 16)
    g = int(hex_str[2:4], 16)
    b = int(hex_str[4:6], 16)
    return (r, g, b, alpha)


def build_heatmap_lut() -> np.ndarray:
    """构建 256×4 uint8 电生理热图色带：深蓝黑 -> 青 -> 翠绿 -> 琥珀 -> 珊瑚 -> 暖白。"""
    stops = np.array(
        [
            [0.00, 11, 15, 23, 255],
            [0.20, 16, 62, 92, 255],
            [0.45, 20, 148, 136, 255],
            [0.70, 245, 158, 11, 255],
            [0.88, 244, 63, 94, 255],
            [1.00, 255, 247, 237, 255],
        ],
        dtype=np.float32,
    )
    positions = stops[:, 0]
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 4), dtype=np.uint8)
    for ch in range(4):
        lut[:, ch] = np.clip(np.interp(grid, positions, stops[:, ch + 1]), 0, 255).astype(np.uint8)
    return lut


def build_dark_stylesheet() -> str:
    """生成全局深色 Qt 样式表。"""
    return f"""
    QMainWindow, QDialog, QWidget {{
        background-color: {BG_DARK};
        color: {TEXT_PRIMARY};
        font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
        font-size: 12px;
    }}
    QFrame#ControlBar, QFrame#PanelCard, QFrame#ChannelTile {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER_COLOR};
        border-radius: 6px;
    }}
    QFrame#ChannelTile {{
        background-color: {BG_CARD};
    }}
    QFrame#ChannelTile:hover {{
        border: 1px solid {ACCENT_PRIMARY};
    }}
    QFrame#ChannelTile[selected="true"] {{
        border: 2px solid {ACCENT_PRIMARY};
        background-color: #162B38;
    }}
    QTabWidget::pane {{
        border: 1px solid {BORDER_COLOR};
        border-radius: 6px;
        background-color: {BG_PANEL};
    }}
    QTabBar::tab {{
        background-color: {BG_INPUT};
        color: {TEXT_MUTED};
        border: 1px solid {BORDER_COLOR};
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        padding: 5px 14px;
        margin-right: 2px;
    }}
    QTabBar::tab:selected {{
        background-color: {BG_PANEL};
        color: {TEXT_PRIMARY};
        border-color: {ACCENT_PRIMARY};
        font-weight: 600;
    }}
    QLabel {{
        background: transparent;
        color: {TEXT_PRIMARY};
    }}
    QLabel#MutedLabel {{
        color: {TEXT_MUTED};
    }}
    QPushButton {{
        background-color: {BG_CARD};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_COLOR};
        border-radius: 4px;
        padding: 4px 10px;
        min-height: 22px;
    }}
    QPushButton:hover {{
        border-color: {ACCENT_PRIMARY};
        background-color: #222C3A;
    }}
    QPushButton:pressed {{
        background-color: #16202C;
    }}
    QPushButton:disabled {{
        color: {TEXT_MUTED};
        background-color: #11161E;
        border-color: #1F2733;
    }}
    QPushButton#PrimaryButton {{
        background-color: #134E6F;
        border-color: {ACCENT_PRIMARY};
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: #19648F;
    }}
    QPushButton#CalibrateButton {{
        background-color: #6B440C;
        border-color: {ACCENT_WARNING};
        font-weight: 600;
    }}
    QPushButton#CalibrateButton:hover {{
        background-color: #875610;
    }}
    QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox {{
        background-color: {BG_INPUT};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_COLOR};
        border-radius: 4px;
        padding: 3px 8px;
        min-height: 22px;
    }}
    QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus {{
        border-color: {ACCENT_PRIMARY};
    }}
    QComboBox QAbstractItemView {{
        background-color: {BG_PANEL};
        color: {TEXT_PRIMARY};
        selection-background-color: #1D4E73;
        border: 1px solid {BORDER_COLOR};
    }}
    QProgressBar {{
        background-color: {BG_INPUT};
        border: 1px solid {BORDER_COLOR};
        border-radius: 4px;
        text-align: center;
        color: {TEXT_PRIMARY};
        min-height: 18px;
    }}
    QProgressBar::chunk {{
        background-color: {ACCENT_PRIMARY};
        border-radius: 3px;
    }}
    QScrollArea {{
        border: none;
        background-color: {BG_DARK};
    }}
    QScrollBar:vertical {{
        background: {BG_DARK};
        width: 11px;
        margin: 2px 1px 2px 1px;
        border: none;
    }}
    QScrollBar::handle:vertical {{
        background: #334155;
        min-height: 32px;
        border-radius: 5px;
        margin: 2px 2px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {ACCENT_PRIMARY};
    }}
    QScrollBar::handle:vertical:pressed {{
        background: #7DD3FC;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        background: transparent;
        border: none;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
    }}
    QScrollBar:horizontal {{
        background: {BG_DARK};
        height: 11px;
        margin: 1px 2px 1px 2px;
        border: none;
    }}
    QScrollBar::handle:horizontal {{
        background: #334155;
        min-width: 32px;
        border-radius: 5px;
        margin: 2px 2px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {ACCENT_PRIMARY};
    }}
    QScrollBar::handle:horizontal:pressed {{
        background: #7DD3FC;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        background: transparent;
        border: none;
    }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
    }}
    QAbstractScrollArea::corner {{
        background: {BG_DARK};
        border: none;
    }}
    QStatusBar {{
        background-color: {BG_PANEL};
        color: {TEXT_PRIMARY};
        border-top: 1px solid {BORDER_COLOR};
    }}
    QStatusBar QLabel {{
        padding: 0 8px;
    }}
    QSplitter::handle {{
        background-color: {BORDER_COLOR};
    }}
    """


# 兼容旧调用名
build_light_stylesheet = build_dark_stylesheet
