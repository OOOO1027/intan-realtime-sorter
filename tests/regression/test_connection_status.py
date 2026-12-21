"""Command success, first waveform and stream health are different states."""

import socket
import threading

import pytest
from test_rhx_client import _make_client, _running_client, _wait_until

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_command_success_cannot_hide_start_failure(qapp) -> None:
    """A failed start must emit failure and retain its cause."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    class BrokenSource(MockDataSource):
        def start_acquisition(self) -> None:
            """Fail after metadata have been returned."""
            raise RuntimeError("5001 wave unavailable")

    win = MainWindow(source_factory=lambda _: BrokenSource(num_channels=16))
    results = []
    win.connect_finished.connect(lambda *args: results.append(args))
    try:
        win._connect_worker(win._op_generation, "rhx", 65536)
        assert results and not results[-1][1]
        assert not win.worker.is_connected and not win.worker.is_running
        win._on_ui_tick()
        assert "5001" in win.connection_label.text()
        assert "已连接" not in win.connection_label.text()
    finally:
        win.close()


@pytest.mark.parametrize("stream", ["waveform", "spike"])
def test_closed_port_revokes_running_status(stream: str) -> None:
    """EOF must be visible even with the optional watchdog turned off."""
    with _running_client(channels_per_port=(4,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        worker = AcquisitionWorker(UIStateStore(4))
        try:
            worker.connect(client)
            worker.start_acquisition()
            assert _wait_until(lambda: client.rx_stats()["waveform_bytes"] > 0, timeout=2)
            assert _wait_until(lambda: worker.state.get_status_snapshot().running, timeout=2)
            sock = getattr(client, f"_{stream}_sock")
            port = sock.getpeername()[1]
            # 从模拟设备端结束发送，使空闲的事件流也能收到真实的 EOF。
            with server.lock:
                peer = next(
                    conn for conn in server._connections
                    if conn.fileno() != -1 and conn.getsockname()[1] == port
                )
            peer.shutdown(socket.SHUT_WR)
            assert _wait_until(lambda: not worker.is_running, timeout=1)
            status = worker.state.get_status_snapshot()
            assert not status.running
            assert str(port) in status.last_error
            assert "部分数据流中断" in client.rx_stats()["connection_state"]
        finally:
            worker.disconnect()


def test_waits_for_valid_waveform_but_silent_spikes_are_ok(qapp) -> None:
    """No event is a valid outcome for an open spike socket."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (server, _):
        allow = threading.Event()
        slots = server._slots

        def gated_slots() -> list[tuple[int, str]]:
            """Delay the first waveform."""
            allow.wait(5)
            return slots()

        server._slots = gated_slots
        client = _make_client(server)
        win = MainWindow(source_factory=lambda _: client)
        try:
            assert win.connect_source()
            win._on_ui_tick()
            assert "命令已连" in win.connection_label.text()
            assert win.start_acquisition()
            win._on_ui_tick()
            assert "等首包" in win.connection_label.text()
            assert not win.state.get_status_snapshot().running
            allow.set()
            assert _wait_until(lambda: win.state.get_status_snapshot().running, timeout=3)
            win._on_ui_tick()
            assert "正常" in win.connection_label.text()
            assert client.rx_stats()["spike_bytes"] == 0
            assert win.worker.active_channels == [0]
            win.disconnect_source()
            assert "已断开" in win.connection_label.text()
        finally:
            allow.set()
            win.close()


def test_command_drop_invalidates_unconfirmed_waveforms() -> None:
    """A lost control socket means future electrode labels cannot be verified."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.start_acquisition()
            assert _wait_until(lambda: bool(client.poll_waveform_blocks(4096)), 3)
            client._command_sock.shutdown(socket.SHUT_RDWR)
            assert _wait_until(lambda: not client.is_connected(), 2)
            assert str(server.cmd_port) in client.rx_stats()["stream_error"]
            assert not client.poll_waveform_blocks(4096)
            assert client.rx_stats()["layout_gap_samples"] > 0
        finally:
            client.disconnect()


def test_only_silent_events_do_not_raise_an_alarm(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even optional diagnostics must tolerate long pauses between events."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    monkeypatch.setenv("INTAN_RX_WATCHDOG", "1")
    win = MainWindow(source_factory=lambda _: MockDataSource(num_channels=1))
    try:
        assert win.connect_source() and win.start_acquisition()
        win.worker.rx_stats = lambda: {
            "waveform_reader_alive": True,
            "spike_reader_alive": True,
            "waveform_bytes": 1000,
            "spike_bytes": 14,
            "waveform_age_s": 0.01,
            "spike_age_s": 20,
        }
        win._write_rx_log = lambda *_: None
        win._check_rx_watchdog(win.state.get_status_snapshot())
        assert not win._rx_alerted
    finally:
        win.close()
