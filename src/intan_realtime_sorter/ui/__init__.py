"""PySide6 + pyqtgraph 两级联动界面模块（1024 通道总览 + 多通道原始/分选对比网格）。

主要负责人：@OOOO1027（对应 Issue #4）
"""

from __future__ import annotations

from typing import Any

from .state import (
    UIStateStore,
    build_nan_joined_curves,
    parse_channel_query,
    select_sorted_channels,
    select_top_active_channels,
)

__all__ = [
    "MainWindow",
    "UIStateStore",
    "build_nan_joined_curves",
    "launch_gui",
    "parse_channel_query",
    "select_sorted_channels",
    "select_top_active_channels",
]


def __getattr__(name: str) -> Any:
    if name in ("MainWindow", "launch_gui"):
        from .main_window import MainWindow, launch_gui

        return MainWindow if name == "MainWindow" else launch_gui
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
