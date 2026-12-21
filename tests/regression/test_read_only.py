"""Exercise the default client against a real command socket."""

import socket

import pytest
from test_rhx_client import _make_client, _running_client, _wait_until

from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_default_session_only_sends_get_including_reconnect() -> None:
    """Include local selection, an actual auto-threshold update and restart."""
    commands: list[str] = []
    worker = AcquisitionWorker(UIStateStore(64))
    for _ in range(2):
        with _running_client(
            channels_per_port=(64,),
            pre_enable=((0, "high"), (5, "high"), (54, "high"), (1, "spike")),
            thresholds={5: -70},
            alternating_counts=40,
        ) as (server, _):
            handle = server._handle_command

            def record(command: str, conn: socket.socket) -> None:
                """Keep the complete on-wire verb list, including shutdown."""
                commands.append(command)
                handle(command, conn)

            server._handle_command = record
            client = _make_client(server)
            try:
                worker.connect(client)
                worker.start_acquisition()
                worker.set_active_channels([54, 5])
                worker.switch_sorter("online_kmeans")
                worker.set_global_threshold(-41.6)
                worker.set_auto_threshold(True)
                assert _wait_until(lambda: bool(worker.auto_threshold_values), timeout=4)
                assert worker.auto_threshold_values[5] == pytest.approx(-4.5 * 3.9 / 0.6745)
                worker.set_auto_threshold(False)
                worker.stop_acquisition()
                worker.start_acquisition()
            finally:
                worker.disconnect()
            assert commands and [c for c in commands if not c.startswith("get ")] == []
            assert server.thresholds[5] == -70
            assert server.flags[0, "high"] is True


def test_read_only_missing_high_fails_without_writes() -> None:
    """An event stream cannot substitute for a missing waveform."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "spike"),)) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            with pytest.raises(RuntimeError, match="HIGH"):
                client.start_acquisition()
            assert not any(server.flags[ch, "high"] for ch in range(2))
        finally:
            client.disconnect()


def test_window_mode_is_explicit_and_locked_during_session(qapp) -> None:
    """Both synchronous connections and the button must use the visible mode."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(4,), pre_enable=((1, "high"),)) as (server, _):
        client = _make_client(server)
        win = MainWindow(source_factory=lambda _: client)
        try:
            assert "只读" in win.access_combo.currentText()
            win.access_combo.setCurrentIndex(win.access_combo.findText("可写"))
            assert win.connect_source()
            assert not win.access_combo.isEnabled()
            assert set(server.status_on_disconnect.values()) == {"Pending"}
        finally:
            win.close()
            assert _wait_until(lambda: qapp.processEvents() or not win._op_inflight, 3)
        assert set(server.status_on_disconnect.values()) == {"Disconnected"}


@pytest.mark.parametrize("read_only", [True, False])
def test_acquire_button_uses_visible_access_mode(qapp, read_only: bool) -> None:
    """Click through the background connection path and observe actual TCP writes."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(4,), pre_enable=((1, "high"),)) as (server, _):
        client = _make_client(server)
        writes = []
        handle = server._handle_command

        def record(command: str, conn: socket.socket) -> None:
            """Keep writes from acquisition through disconnect."""
            if not command.startswith("get "):
                writes.append(command)
            handle(command, conn)

        server._handle_command = record
        win = MainWindow(source_factory=lambda _: client)

        def label_is(text: str) -> bool:
            """Deliver queued connection results and timer updates."""
            qapp.processEvents()
            return win.connection_label.text().startswith(text)

        try:
            win.show()
            qapp.processEvents()
            assert win.access_combo.currentText() == "只读"
            if not read_only:
                win.access_combo.setCurrentText("可写")
            win.acquire_btn.click()
            assert _wait_until(lambda: label_is("正常"), 4)
            assert not win.access_combo.isEnabled()
            assert win.worker.active_channels == ([1] if read_only else [0, 1, 2, 3])
            win.acquire_btn.click()
            assert _wait_until(lambda: label_is("已断开"), 3)
            assert win.access_combo.isEnabled()
            assert bool(writes) != read_only
            assert server._slots() == [(1, "high")]
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()
