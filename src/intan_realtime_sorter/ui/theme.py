"""浅色（白底黑字）电生理界面配色方案、颜色表与 Qt 样式表。

颜色参考 Intan RHX：窗口浅灰 #F0F0F0、输入/列表纯白、黑色文字、Windows 蓝 #0078D7。
"""

from __future__ import annotations

import numpy as np

BG_DARK = "#F0F0F0"
BG_PANEL = "#E3E3E3"
BG_CARD = "#EBEBEB"
BG_INPUT = "#F5F5F5"
BG_PLOT = "#000000"
BORDER_COLOR = "#C8C8C8"
PLOT_BORDER = "#8A8A8A"
TEXT_PRIMARY = "#000000"
TEXT_MUTED = "#555555"
ACCENT_PRIMARY = "#005DB4"
ACCENT_SUCCESS = "#003D3D"
ACCENT_WARNING = "#8C4A00"
ACCENT_DANGER = "#751878"
# 黑底绘图区里的前景（坐标轴/刻度文字）与次要文字颜色
PLOT_FG = "#D0D0D0"
PLOT_MUTED = "#9A9A9A"

RAW_SPIKE_RGBA: tuple[int, int, int, int] = (60, 60, 60, 110)
UNSORTED_NOISE_RGBA: tuple[int, int, int, int] = (110, 110, 110, 120)

# 黑底组色同时用形状编码，含 U0 在内检查两种红绿色觉缺陷。
UNIT_COLORS: tuple[str, ...] = (
    "#E8B000", "#30D9FF", "#775CF9", "#D4FC9F",
    "#688000", "#8070A0", "#68A0F8", "#A0D0A0",
)


UNIT_SYMBOLS = ("x", "o", "s", "t1", "d", "t", "+", "star", "h")
UNIT_GLYPHS = tuple("×○□△◇▽＋☆⬡")


def slot(uid: int) -> int:
    """Map an identifier to a display slot only."""
    return 1 + (uid - 1) % 8 if uid > 0 else 0


def unit_symbol(uid: int) -> str:
    """Return the scatter marker."""
    return UNIT_SYMBOLS[slot(uid)]


def unit_glyph(uid: int) -> str:
    """Return the corresponding text marker."""
    return UNIT_GLYPHS[slot(uid)]


GRADE_NAMES = {
    "SUA": "良好分离",
    "MUA": "多单元",
    "NOISE": "噪声",
    "INSUFFICIENT": "样本不足",
    "PENDING": "待评",
    "BAD_CHANNEL": "坏道组",
}


def get_unit_color_hex(unit_id: int) -> str:
    """根据神经元编号返回十六进制颜色字符串。"""
    if unit_id <= 0:
        return "#9E9E9E"
    return UNIT_COLORS[(unit_id - 1) % len(UNIT_COLORS)]


def get_unit_color_rgba(unit_id: int, alpha: int = 255) -> tuple[int, int, int, int]:
    """根据神经元编号返回 RGBA 元组（0-255）。"""
    if unit_id <= 0:
        return (158, 158, 158, alpha)
    hex_str = get_unit_color_hex(unit_id).lstrip("#")
    r = int(hex_str[0:2], 16)
    g = int(hex_str[2:4], 16)
    b = int(hex_str[4:6], 16)
    return (r, g, b, alpha)


def build_heatmap_lut() -> np.ndarray:
    """构建 256×4 uint8 电生理热图色带：白、浅黄、橙、灰、暗紫。"""
    stops = np.array(
        [
            [0, 255, 255, 255, 255],
            [1/7, 255, 229, 138, 255],
            [2/7, 249, 189, 111, 255],
            [3/7, 231, 146, 103, 255],
            [4/7, 133, 133, 133, 255],
            [5/7, 104, 104, 104, 255],
            [6/7, 93, 57, 77, 255],
            [1, 54, 13, 34, 255],
        ],
        dtype=np.float32,
    )
    positions = stops[:, 0]
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 4), dtype=np.uint8)
    for ch in range(4):
        values = np.interp(grid, positions, stops[:, ch + 1])
        lut[:, ch] = np.clip(values, 0, 255).round().astype(np.uint8)
    return lut


def cell_ink(rgb: np.ndarray) -> str:
    """Choose the higher-contrast text color using linear relative luminance."""
    s = np.asarray(rgb, dtype=float) / 255
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    y = linear @ [0.2126, 0.7152, 0.0722]
    return "#000000" if (y + 0.05) ** 2 >= 0.0525 else "#FFFFFF"


def combo_style_rules() -> str:
    """顶部下拉框、TDT 通道选择、逐通道网格通道共用的 QComboBox 样式规则。"""
    return "\n".join(
        [
            "QComboBox {",
            f"    background-color: {BG_INPUT};",
            f"    color: {TEXT_PRIMARY};",
            "    border: 1px solid #ADADAD;",
            "    border-radius: 4px;",
            "    padding: 3px 8px;",
            "    min-height: 22px;",
            "}",
            "QComboBox:focus { border-color: #0078D7; }",
            "QComboBox QAbstractItemView {",
            f"    background-color: {BG_INPUT};",
            f"    color: {TEXT_PRIMARY};",
            "    selection-background-color: #CCE8FF;",
            f"    selection-color: {TEXT_PRIMARY};",
            f"    border: 1px solid {BORDER_COLOR};",
            "}",
        ]
    )


def build_light_stylesheet() -> str:
    """生成全局浅色（白底黑字）Qt 样式表。"""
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
        background-color: #E5F1FB;
    }}
    QTabWidget::pane {{
        border: 1px solid {BORDER_COLOR};
        border-radius: 6px;
        background-color: {BG_PANEL};
    }}
    QTabWidget#RightTabs::pane {{
        border: 1px solid {BORDER_COLOR};
        border-radius: 6px;
        background-color: {BG_PLOT};
    }}
    QTabBar::tab {{
        background-color: #E9E9E9;
        color: #333333;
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
    QCheckBox {{
        background-color: {BG_PANEL};
        color: {TEXT_PRIMARY};
    }}
    QPushButton {{
        background-color: #F5F5F5;
        color: {TEXT_PRIMARY};
        border: 1px solid #ADADAD;
        border-radius: 4px;
        padding: 4px 10px;
        min-height: 22px;
    }}
    QPushButton:hover {{
        border-color: #0078D7;
        background-color: #E5F1FB;
    }}
    QPushButton:pressed {{
        background-color: #CCE8FF;
    }}
    QPushButton:disabled {{
        color: #888888;
        background-color: #F0F0F0;
        border-color: #DDDDDD;
    }}
    QPushButton#PrimaryButton {{
        background-color: #F5F5F5;
        border-color: #0078D7;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: #CCE8FF;
    }}
    QPushButton#CalibrateButton {{
        background-color: #F5F5F5;
        border-color: {ACCENT_WARNING};
        font-weight: 600;
    }}
    QPushButton#CalibrateButton:hover {{
        background-color: #FFE8A3;
    }}
    QLineEdit, QDoubleSpinBox, QSpinBox {{
        background-color: {BG_INPUT};
        color: {TEXT_PRIMARY};
        border: 1px solid #ADADAD;
        border-radius: 4px;
        padding: 3px 8px;
        min-height: 22px;
    }}
    QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus {{
        border-color: #0078D7;
    }}
    {combo_style_rules()}
    QProgressBar {{
        background-color: {BG_INPUT};
        border: 1px solid {BORDER_COLOR};
        border-radius: 4px;
        text-align: center;
        color: {TEXT_PRIMARY};
        min-height: 18px;
    }}
    QProgressBar::chunk {{
        background-color: #0078D7;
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
        background: #C6C6C6;
        min-height: 32px;
        border-radius: 5px;
        margin: 2px 2px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #A0A0A0;
    }}
    QScrollBar::handle:vertical:pressed {{
        background: #808080;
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
        background: #C6C6C6;
        min-width: 32px;
        border-radius: 5px;
        margin: 2px 2px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: #A0A0A0;
    }}
    QScrollBar::handle:horizontal:pressed {{
        background: #808080;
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
        background-color: {BG_DARK};
        color: {TEXT_PRIMARY};
        border-top: 1px solid {BORDER_COLOR};
    }}
    QStatusBar QLabel {{
        padding: 0 8px;
    }}
    QSplitter::handle {{
        background-color: {BORDER_COLOR};
    }}
    QSplitter#RowViewPage {{
        background-color: {BG_PLOT};
    }}
    """


# 兼容旧调用名
build_dark_stylesheet = build_light_stylesheet

