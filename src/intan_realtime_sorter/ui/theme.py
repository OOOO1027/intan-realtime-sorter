"""Shared colors, redundant unit encodings and Qt style."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor, QFontDatabase, QGuiApplication

BG_DARK = "#0E141C"
BG_PANEL = "#151E2A"
BG_CARD = "#192431"
BG_INPUT = BG_PLOT = "#101821"
BORDER_COLOR = "#2B3B4E"
EDGE = "#60758A"
TEXT_PRIMARY = "#E8EEF5"
TEXT_MUTED = "#ACBDCF"
ACCENT_PRIMARY = "#189CF0"
ACCENT_WARNING = "#FFCE67"
ACCENT_DANGER = "#FC91D0"
REFERENCE = "#94A3B8"
UNIT_PALETTE = UNIT_COLORS = tuple(
    "#189CF0 #A86018 #A830CC #0C846C #FC1884 #0060FC #A878B4 #18B400".split()
)
STATUS_PALETTE = dict(
    zip(("normal", "warning", "bad", "error", "unknown"), (*UNIT_PALETTE[:4], REFERENCE))
)
UNIT_SYMBOLS = ("x", "o", "s", "t", "d", "t1", "+", "star", "h")
UNIT_GLYPHS = tuple("×○□△◇▽＋☆⬡")
DASHES = (
    [1, 3],
    None,
    [8, 3],
    [5, 2, 1, 2],
    [3, 2],
    [6, 2, 1, 2, 1, 2],
    [8, 2, 3, 2],
    [1, 2],
    [3, 2, 3, 5],
)
CIVIDIS_LUT_32 = np.array(
    [
        tuple(bytes.fromhex(c))
        for c in (
            "00224E 00285B 002E6A 083370 1C396F 293F6E 33446D 3D4A6C "
            "45506C 4D556C 555B6D 5C616E 646770 6B6D72 727274 787877 "
            "807F78 888578 908B78 979177 A09875 A89E73 B0A571 B9AB6D "
            "C1B26A CBB965 D3C05F DCC859 E5CF52 EFD748 F8DF3C FEE838"
        ).split()
    ],
    np.uint8,
)


def slot(uid: int) -> int:
    """Map an identifier to a display slot only."""
    return 1 + (uid - 1) % 8 if uid > 0 else 0


def unit_color(uid: int) -> str:
    """Return the opaque mark color."""
    return UNIT_PALETTE[slot(uid) - 1] if uid > 0 else REFERENCE


get_unit_color_hex = unit_color


def unit_qcolor(uid: int) -> QColor:
    """Return a fresh Qt color."""
    return QColor(unit_color(uid))


def unit_symbol(uid: int) -> str:
    """Return the scatter marker."""
    return UNIT_SYMBOLS[slot(uid)]


def unit_glyph(uid: int) -> str:
    """Return the corresponding text marker."""
    return UNIT_GLYPHS[slot(uid)]


def status_color(key: str) -> str:
    """Return a health marker color."""
    return STATUS_PALETTE.get(key, REFERENCE)


def get_unit_color_rgba(unit_id: int, alpha: int = 255) -> tuple[int, int, int, int]:
    """Return a unit color with explicit opacity."""
    return (*unit_qcolor(unit_id).getRgb()[:3], alpha)


def build_heatmap_lut() -> np.ndarray:
    """Return a copy of the discrete cividis ramp."""
    return CIVIDIS_LUT_32.copy()


def rate_to_qcolor(rate: float, max_rate: float = 50) -> QColor:
    """Clamp a metric to the displayed range."""
    i = round(31 * min(1, max(0, rate / max(max_rate, 1e-9))))
    return QColor(*map(int, CIVIDIS_LUT_32[i]))


def build_dark_stylesheet() -> str:
    """Use logical pixels across platforms."""
    mono = ("Menlo", "Consolas", "SF Mono", "monospace")
    fonts = set(QFontDatabase.families()) if QGuiApplication.instance() else set()
    cjk = ("PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "sans-serif")
    primary = next((f for f in cjk if f in fonts), "sans-serif")
    family = next((f for f in mono if f in fonts), "monospace")
    return """
    QWidget { color:#E8EEF5;
         font:13px "@cjk"; }
    QMainWindow,QDialog,QTabWidget::pane,QScrollArea,QStatusBar {background:#0E141C;border:0;}
    QFrame#PanelCard,QGroupBox {background:#151E2A; border:1px solid #2B3B4E;border-radius:6px;}
    QWidget#RowSurface {background:#151E2A;}
    QLabel#KPI {font-family:"@mono";}
    QGroupBox {margin-top:14px;padding:9px;}
    QGroupBox::title {subcontrol-origin:margin;left:10px;}
    QLabel#MutedLabel {color:#ACBDCF;font-size:12px;}
    QLabel#KPI {background:#192431;border:1px solid #2B3B4E;border-radius:6px;padding:0 6px;}
    QComboBox,QLineEdit,QSpinBox,QDoubleSpinBox,QPushButton,QTabBar::tab {
        background:#192431;
        border:1px solid #60758A;border-radius:4px;padding:4px 6px;min-height:18px;}
    QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit,QAbstractItemView,QToolTip {
        background:#101821;color:#E8EEF5;selection-background-color:#275075;}
    QPushButton:hover,QComboBox:hover,QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus {
        border:1px solid #189CF0;background:#223950;}
    QPushButton#PrimaryButton,QPushButton:checked {background:#189CF0;
        color:#101821;font-weight:bold;}
    QPushButton#DangerButton {color:#FFCE67;border-color:#A86018;}
    QWidget:disabled {color:#8295A9;}
    QCheckBox {spacing:4px;}
    QCheckBox::indicator {width:16px;height:16px;border:1px solid #60758A;
        border-radius:4px;background:#101821;}
    QCheckBox::indicator:hover {border-color:#189CF0;}
    QCheckBox::indicator:checked {background:#189CF0;
        border:2px solid #E8EEF5;width:14px;height:14px;}
    QTabBar::tab {padding:6px 16px;
        margin-right:4px;border-color:#2B3B4E;color:#ACBDCF;font-size:14px;}
    QTabBar::tab:selected {color:#E8EEF5;border-bottom:2px solid #189CF0;background:#20374A;}
    QTableWidget {gridline-color:#2B3B4E;alternate-background-color:#151E2A;border:0;}
    QHeaderView::section {background:#192431;color:#ACBDCF;border:0;padding:4px;font-size:12px;}
    QScrollBar {background:#101821;}
    QScrollBar:vertical {width:12px;}
    QScrollBar:horizontal {height:12px;}
    QScrollBar::handle {background:#60758A;border-radius:5px;min-height:24px;min-width:24px;}
    QScrollBar::add-line,QScrollBar::sub-line {height:0;width:0;}
    QStatusBar::item {border:0;}
    """.replace("@mono", family).replace("@cjk", primary)
