"""Run real Qt actions while a loopback RHX connection is slow or interrupted."""

import socket
import threading
import time
from collections.abc import Callable, Sequence

import pytest
from test_b01_b25_ui import MainWindow, Qt, QTest
from test_rhx_client import _running_client

from devtools.mock_source import MockDataSource

pytest.importorskip("PySide6")
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox


def _pump(app: QApplication, check: Callable[[], bool], limit: float = 4) -> None:
    end = time.monotonic() + limit
    while not check() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.002)
    assert check()


def test_i1_close_restores_before_leaving(qapp: QApplication) -> None:
    """Slow down every restore round trip, then refuse one HIGH restoration."""
    outputs = tuple((i, band) for i in range(32) for band in ("high", "spike"))
    with _running_client(channels_per_port=(32,), pre_enable=outputs) as (server, client):
        w = MainWindow(source_factory=lambda _: client)
        w.access_combo.setCurrentText("可写")
        w.show()
        QTest.mouseClick(w.acquire_btn, Qt.LeftButton)
        _pump(qapp, lambda: not w._op_inflight)
        assert w.worker.is_running and not server.flags[31, "high"]
        send, apply = client._send_commands, server._apply_set
        ticks, messages, commands = [], [], []

        def slow(batch: Sequence[str]) -> None:
            time.sleep(0.05)
            commands.append(batch[0])
            send(batch)

        def refuse(key: str, value: str) -> None:
            if key.lower() != "a-031.tcpdataoutputenabledhigh":
                apply(key, value)

        def tick() -> None:
            ticks.append(w.connection_label.text())
            box = qapp.activeModalWidget()
            if isinstance(box, QMessageBox):
                messages.append((w.isVisible(), box.text()))
                box.accept()

        server._apply_set = refuse
        client._send_commands = slow
        timer = QTimer(w)
        timer.timeout.connect(tick)
        timer.start(10)
        t = time.monotonic()
        closed = w.close()
        elapsed = time.monotonic() - t
        _pump(qapp, lambda: not w.isVisible(), 15)
        timer.stop()
        print("I1 close_ms", elapsed * 1000, "ticks", len(ticks), "calls", len(commands), messages)
        assert not closed and elapsed < 0.3 and len(ticks) > 50
        assert "正在恢复 RHX 设置…" in ticks
        assert len(messages) == 1 and messages[0][0] and "A-031" in messages[0][1]
        assert not client.is_connected() and all(server.flags[i, "high"] for i in range(31))


def test_i2_failed_connect_reports_restore(qapp: QApplication) -> None:
    """Cut the socket during the first channel lookup, after changing three settings."""
    with _running_client(channels_per_port=(2,)) as (server, client):
        handle = server._handle_command

        def drop(command: str, sock: socket.socket) -> None:
            if "numberamplifierchannels" in command.lower():
                sock.shutdown(socket.SHUT_RDWR)
            else:
                handle(command, sock)

        server._handle_command = drop
        w = MainWindow(source_factory=lambda _: client)
        w.access_combo.setCurrentText("可写")
        try:
            w.acquire_btn.click()
            _pump(qapp, lambda: not w._op_inflight)
            missing = client.rx_stats()["restore_failures"]
            text = w.connection_label.toolTip()
            print("I2", text)
            assert len(missing) == 3
            assert "恢复失败" in text and all(key in text for key in missing)
        finally:
            w.close()


@pytest.mark.parametrize("phase", ["connect", "start_acquisition"])
def test_u1_clicks_during_connection(
    qapp: QApplication, phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Click Snaps, menus and channel controls during a 500 ms RHX wait."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (_, client):
        w = MainWindow(source_factory=lambda _: client)
        w.show()
        qapp.processEvents()
        started = threading.Event()
        operation = getattr(client, phase)

        def slow() -> object:
            started.set()
            time.sleep(0.5)
            return operation()

        monkeypatch.setattr(client, phase, slow)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
        monkeypatch.setattr("intan_realtime_sorter.ui.main_window.save_settings", lambda _: True)
        ticks = []
        timer = QTimer(w)
        timer.timeout.connect(lambda: ticks.append(time.monotonic()))
        try:
            QTest.mouseClick(w.acquire_btn, Qt.LeftButton)
            assert started.wait(2)
            timer.start(10)
            t = time.monotonic()
            QTest.mouseClick(w.heatmap_panel.snaps_btn, Qt.LeftButton)
            bar = w.right_tabs.tabBar()
            QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(1).center())
            for combo in (w.sorter_combo, w.mode_combo, w.grid_size_combo):
                QTest.keyClick(combo, Qt.Key_Down)
            w.prep_btn.menu().actions()[0].trigger()
            w.import_map_action.trigger()
            QTest.keyClick(w.recv_buffer_spin, Qt.Key_Up)
            elapsed = time.monotonic() - t
            _pump(qapp, lambda: not w._op_inflight)
            count = sum(t <= tick < t + 0.45 for tick in ticks)
            print("U1", phase, "clicks_ms", elapsed * 1000, "ticks_first450ms", count)
            assert elapsed < 0.3 and count >= 10
            assert w.worker.is_running
        finally:
            timer.stop()
            w.close()


@pytest.mark.parametrize("auto_start", [False, True])
def test_u2_show_before_connect_and_retry(qapp: QApplication, auto_start: bool) -> None:
    """An automatic connection retries off the GUI thread and honors connect-only."""
    source = MockDataSource(num_channels=2)
    calls = []

    def factory(_: str) -> MockDataSource:
        calls.append(threading.current_thread())
        if len(calls) == 1:
            raise OSError("first attempt")
        return source

    w = MainWindow(source_factory=factory, auto_connect=True, auto_start=auto_start)
    try:
        assert not calls
        w.show()
        _pump(qapp, lambda: len(calls) == 2 and not w._op_inflight)
        assert all(t != threading.current_thread() for t in calls)
        assert w.worker.is_connected and w.worker.is_running == auto_start
        assert not w._listen_timer.isActive()
        if not auto_start:
            w.acquire_btn.click()
            _pump(qapp, lambda: not w._op_inflight)
            assert w.worker.is_running and len(calls) == 2
    finally:
        w.close()


def test_u1_queued_edits_cannot_wait_on_connect(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Already queued changes must not apply an unseen selection or wait for the lock."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (_, client):
        w = MainWindow(source_factory=lambda _: client)
        started = threading.Event()
        original = client.connect

        def slow() -> object:
            started.set()
            time.sleep(0.5)
            return original()

        monkeypatch.setattr(client, "connect", slow)
        monkeypatch.setattr("intan_realtime_sorter.ui.main_window.save_settings", lambda _: True)
        try:
            w.acquire_btn.click()
            assert started.wait(2)
            selectors = (w.sorter_combo, w.mode_combo, w.grid_size_combo)
            selected = [c.currentIndex() for c in selectors]
            buffer = w.recv_buffer_spin.value()
            toggles = [*w.prep_btn.menu().actions()[:3], w.artifact_reject_check]
            checks = [a.isChecked() for a in toggles]
            t = time.monotonic()
            for toggle in toggles:
                toggle.setChecked(not toggle.isChecked())
            w.heatmap_panel.resetChannelsRequested.emit()
            w._join_snaps()
            w._adjust_threshold(-5)
            for combo in selectors:
                combo.setCurrentIndex(1 - combo.currentIndex())
            w.recv_buffer_spin.setValue(2 if buffer != 2 else 3)
            elapsed = time.monotonic() - t
            _pump(qapp, lambda: not w._op_inflight)
            print("U1 queued_ms", elapsed * 1000, "checks", [a.isChecked() for a in toggles])
            assert elapsed < 0.3
            assert [a.isChecked() for a in toggles] == checks
            assert [c.currentIndex() for c in selectors] == selected
            assert w.recv_buffer_spin.value() == buffer
        finally:
            w.close()
