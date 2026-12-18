"""A-09. Model asynchronous port status after the data client disconnects."""

import socket

import pytest
from test_rhx_client import _FakeRHX, _make_client, _wait_until


class _DelayedPorts(_FakeRHX):
    def __init__(self, delay: float) -> None:
        super().__init__(channels_per_port=(2,), data_port_status="Disconnected")
        self.delay = delay
        self.busy_reads = 0

    def _data_connection(self, listener: socket.socket, key: str) -> None:
        with listener.accept()[0] as sock:
            with self.lock:
                self._connections.append(sock)
                assert self.data_port_status[key] == "Pending"
                policy = self.status_on_disconnect[key]
                self.data_port_status[key] = "Connected"
            sock.recv(1)
            if not self.stop.wait(self.delay):
                self.data_port_status[key] = policy

    def _serve_spikes(self) -> None:
        self._data_connection(self._spike_server, "TCPSpikeDataSocket")

    def _serve_waveform(self) -> None:
        self._data_connection(self._wave_server, "TCPWaveformDataSocket")

    def _reply_for_get(self, param: str) -> str:
        reply = super()._reply_for_get(param)
        if reply.endswith(".status Connected"):
            self.busy_reads += 1
        return reply


@pytest.mark.parametrize("delay", [0.25, 1.0])
def test_wait_for_delayed_pending_before_restoring_data_ports(delay: float) -> None:
    """Observe Connected after socket close and restore both originally disabled ports."""
    server = _DelayedPorts(delay).start()
    client = _make_client(server)
    client.config.read_only = False
    try:
        client.connect()
        client.start_acquisition()
        assert _wait_until(lambda: set(server.data_port_status.values()) == {"Connected"}, 1)
        client.disconnect()
        assert server.busy_reads
        assert set(server.data_port_status.values()) == {"Disconnected"}
        assert not client.rx_stats()["restore_skipped"]
        assert not client.rx_stats()["restore_failures"]
    finally:
        client.disconnect()
        server.close()
