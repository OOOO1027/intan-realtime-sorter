"""Verify an endpoint before any writes and guide users when ports remain quiet."""

import logging
import socket
import threading
import time

import pytest

from intan_realtime_sorter.io.rhx_client import RHXClient, RHXConnectionConfig


@pytest.mark.parametrize("answer", [b"", b"HTTP/1.1 200 OK\r\n\r\n", b"Return: Wrong 1"])
def test_non_rhx_gets_one_probe(answer: bytes, caplog: pytest.LogCaptureFixture) -> None:
    """Even a writable connection must identify its peer before changing anything."""
    received = bytearray()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(3)
        port = listener.getsockname()[1]

        def serve() -> None:
            """Consume requests until the client disconnects."""
            conn, _ = listener.accept()
            with conn:
                while part := conn.recv(1024):
                    received.extend(part)
                    if answer:
                        conn.sendall(answer)

        reader = threading.Thread(target=serve, daemon=True)
        reader.start()
        c = RHXClient(RHXConnectionConfig(command_port=port, read_only=False))
        start = time.monotonic()
        with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError) as error:
            c.connect()
        reader.join(2)
        assert not reader.is_alive()
        assert time.monotonic() - start < 1.8
        assert received.startswith(b"get ") and received.count(b";") == 1
        for hint in (str(port), "RHX", "Commands", "Remain Pending", "隔空播放", "换端口"):
            assert hint in str(error.value) and hint in caplog.text
        assert not c.is_connected()


def test_quiet_ports_are_actionable_without_inventing_a_disconnect() -> None:
    """Silence at start is ambiguous. Spikes can legitimately stay silent."""
    c = RHXClient(RHXConnectionConfig(waveform_port=6504, spike_port=6505))
    c._connected = c._running = True
    c._started_at = time.monotonic() - 8
    stats = c.rx_stats()
    assert stats["connection_state"] == "等首包" and not stats["stream_error"]
    hint = stats.get("port_hint", "")
    assert all(x in hint for x in ("6504", "6505", "HIGH", "SPK", "Data Output",
                                   "Remain Pending", "换端口"))
    c._last_waveform_release = c._last_waveform_rx = time.monotonic()
    stats = c.rx_stats()
    assert stats["connection_state"] == "正常"
    assert "6505" in stats["port_hint"] and "无事件" in stats["port_hint"]
    c._last_spike_rx = time.monotonic()
    assert not c.rx_stats()["port_hint"]
