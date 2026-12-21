"""Instrument-facing checks at compact resolution, using no real RHX connection."""

import socket
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QLineEdit, QSpinBox
from test_b01_b25_ui import MainWindow, _block, _peak

from intan_realtime_sorter.ui import app_settings

pytest_plugins = ("test_b01_b25_ui",)


def test_header_uses_preview_cut(window: MainWindow) -> None:
    """The summary is deliberately one worker batch behind both preview panes."""
    state = window.state
    state.commit_batch([_block([0])], [_peak(100)], [], None, {})
    earlier = state.display_epoch()
    new = [_peak(30100, uid=0)] + [_peak(30200+i*60) for i in range(40)]
    state.commit_batch([_block([0], 30000)], new, [], None, {})
    row = window.spike_panel._rows[0]
    row.update_from_state(state, 1, earlier)
    assert "共 41 条" in row._panes[1].title.text()
    assert "共 1 条" in row._panes[0].title.text()
    assert "42 峰 · 未分组 1" in row.header.text()


def test_network_dialog_persists_only_endpoint(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choose three ports, then verify a new window uses them in read-only mode."""
    monkeypatch.setattr(app_settings, "_candidates", lambda: [tmp_path / "settings.json"])
    w = MainWindow()
    try:
        w.resize(1366, 768)
        w.show()
        w.access_combo.setCurrentIndex(1)
        assert hasattr(w, "network_btn")
        w.network_btn.click()
        qapp.processEvents()
        d = w.findChild(QDialog, "network_dialog")
        assert d and d.isVisible()
        d.findChild(QLineEdit).setText("localhost")
        buttons = d.findChild(QDialogButtonBox)
        for key, port in zip(("command_port", "waveform_port", "spike_port"), (6503, 6504, 6504)):
            d.findChild(QSpinBox, key).setValue(port)
        buttons.button(QDialogButtonBox.Save).click()
        assert d.isVisible() and not (tmp_path / "settings.json").exists()
        d.findChild(QSpinBox, "spike_port").setValue(6505)
        buttons.button(QDialogButtonBox.Save).click()
        assert not d.isVisible()
        assert w.width() == 1366
    finally:
        w.close()
    other = MainWindow()
    try:
        cfg = other._make_source("rhx", other.access_combo.currentIndex() == 0, 1 << 22).config
        assert cfg.read_only and cfg.host == "localhost"
        assert (cfg.command_port, cfg.waveform_port, cfg.spike_port) == (6503, 6504, 6505)
    finally:
        other.close()


def test_lag_visible_above_both_views(window: MainWindow) -> None:
    """A rate warning is visible at once and replaced by the actual stream error."""
    message = (
        "RHX 发出的数据跟不上实时，已落后 1.2 秒。"
        "请在 RHX 的 Data Output 里减少输出的 HIGH 通道。"
    )
    stats = {"connection_state": "正常", "lag_warning": message}
    window.worker.rx_stats = lambda: stats.copy()
    for tab in (window.spike_panel, window.snaps_panel):
        if tab is window.snaps_panel:
            window.right_tabs.setCurrentWidget(tab)
        window._on_ui_tick()
        assert any(message in x.text() for x in window.findChildren(QLabel) if x.isVisible())
    stats["stream_error"] = "6504 超过 2 秒没有新确认的波形"
    window._on_ui_tick()
    assert not any(message in x.text() for x in window.findChildren(QLabel) if x.isVisible())


def test_silent_peer_does_not_freeze_or_retry(
    qapp: QApplication,
) -> None:
    """Exercise the ordinary Connect button against a real, silent TCP listener."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        from intan_realtime_sorter.io import RHXClient, RHXConnectionConfig

        c = RHXClient(RHXConnectionConfig(command_port=port))
        win = MainWindow(source_factory=lambda _: c)
        ticks = []
        timer = QTimer()
        timer.timeout.connect(lambda: ticks.append(time.monotonic()))
        try:
            win.show()
            timer.start(20)
            win.acquire_btn.click()
            end = time.monotonic() + 2
            while win._op_inflight and time.monotonic() < end:
                qapp.processEvents()
                time.sleep(0.005)
            assert len(ticks) > 8 and not win._op_inflight
            assert not win._listen_mode
            assert any("Remain Pending" in x.text() and "隔空播放" in x.text()
                       for x in win.findChildren(QLabel) if x.isVisible())
        finally:
            timer.stop()
            win.close()
