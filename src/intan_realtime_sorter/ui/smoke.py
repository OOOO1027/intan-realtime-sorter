"""使用真实 Qt 控件和合成波形检查发行包，无需硬件、记录文件或 pytest。"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable

import numpy as np

from ..io.mock_source import MockDataSource

_TIMEOUT_S = 20.0


def _check_window() -> int:
    from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QThread
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(["intan-smoke", "-platform", "offscreen"])
    if not isinstance(app, QApplication) or app.thread() != QThread.currentThread():
        raise RuntimeError("当前线程没有可用的 QApplication")

    source = MockDataSource(num_channels=4, spike_prob_per_block=0.65, seed=42)

    def mock_only(key: str) -> MockDataSource:
        if key != "mock":
            raise RuntimeError(f"冒烟测试只允许模拟数据源，实际为 {key}")
        return source

    deadline = time.monotonic() + _TIMEOUT_S
    win = MainWindow(
        default_source="mock",
        auto_connect=False,
        auto_start=False,
        source_factory=mock_only,
        calib_duration_s=0.5,
    )
    # 已有 Qt 应用时不显示额外窗口，也不因测试窗口关闭而退出宿主。
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
    threads: list[threading.Thread | None] = []
    worker = win.worker

    def has_waveform(curve) -> bool:
        samples = curve.getData()[1]
        return samples is not None and bool(np.any(np.isfinite(samples)))

    def wait_for(stage: str, ready: Callable[[], bool]) -> None:
        while time.monotonic() < deadline:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            status = win.state.get_status_snapshot()
            if status.last_error:
                raise RuntimeError(f"{stage}失败，{status.last_error}")
            if ready():
                return
            time.sleep(0.01)
        raise TimeoutError(f"{stage}超时，{win.state.get_status_snapshot().calib_message}")

    try:
        win.show()
        win.connect_btn.click()
        wait_for("连接模拟源", lambda: source.is_connected() and win.acquire_btn.isEnabled())
        win.acquire_btn.click()
        wait_for("开始采集", lambda: worker.is_running and win.calibrate_btn.isEnabled())
        # stop 会清空工作线程引用，需提前保留以验证其确实退出。
        threads.extend((source._worker, worker._thread))
        win.calibrate_btn.click()
        wait_for(
            "校准和波形绘制",
            lambda: (
                win.calib_progress.value() == 100
                and win.state.get_status_snapshot().total_unit_count > 0
                and has_waveform(win.channel_grid._tiles[0].raw_curve)
            ),
        )
        units = win.state.get_status_snapshot().total_unit_count
        win.bottom_tabs.setCurrentWidget(win.raster_panel)
        wait_for(
            "栅格图已分选事件绘制",
            lambda: (
                win.raster_panel.isVisible()
                and any(
                    len(item.data) > 0
                    for uid, item in win.raster_panel._scatter_items.items()
                    if uid > 0
                )
            ),
        )
        win.bottom_tabs.setCurrentWidget(win.snaps_panel)
        wait_for(
            "分选工作台绘制",
            lambda: (
                win.snaps_panel.isVisible()
                and has_waveform(win.snaps_panel.trace_curve)
                and any(
                    has_waveform(curve)
                    for uid, curve in win.snaps_panel.snap_wave_curves.items()
                    if uid > 0
                )
            ),
        )
        if win.grab().isNull():
            raise RuntimeError("主窗口离屏绘制结果为空")
        win.acquire_btn.click()
        wait_for("停止采集", lambda: not worker.is_running)
    finally:
        win.close()
        threads.append(worker._fit_thread)
        win.deleteLater()
        QCoreApplication.sendPostedEvents(win, QEvent.Type.DeferredDelete)
        for thread in threads:
            if thread is not None:
                thread.join(timeout=2.0)
                if thread.is_alive():
                    raise RuntimeError(f"关闭后后台线程仍在运行，{thread.name}")
        if source.is_connected() or worker.is_connected or worker.is_running:
            raise RuntimeError("关闭后数据源仍处于连接状态")
    return units


def run_ui_smoke() -> int:
    """检查模拟采集、校准、绘图、停止与关闭，失败时返回非零退出码。"""
    old_platform = os.environ.get("QT_QPA_PLATFORM")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    try:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("请在主线程运行界面冒烟测试")
        units = _check_window()
    except Exception as exc:
        print(f"UI smoke failed — {type(exc).__name__} — {exc}", file=sys.stderr)
        return 1
    finally:
        if old_platform is None:
            os.environ.pop("QT_QPA_PLATFORM", None)
        else:
            os.environ["QT_QPA_PLATFORM"] = old_platform
    print(f"UI smoke passed — 合成波形已校准 {units} 个单元，栅格、工作台与正常退出均通过")
    return 0
