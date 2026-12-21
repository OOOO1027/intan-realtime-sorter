"""Exercise the actual monitor, including the trailing runmode queries."""

import socket
from collections import Counter
from threading import Event

import numpy as np
import pytest
from test_rhx_client import (
    _collect_blocks,
    _expected_uv,
    _make_client,
    _running_client,
    _wait_until,
)

from intan_realtime_sorter.io.rhx_client import RHXClient


@pytest.mark.parametrize("channels", [16, 128, 1024])
def test_minute_of_regular_read_only_checks(channels: int) -> None:
    """Count the actual command lists, advancing only scheduled waits by 60 s."""
    c = RHXClient()
    c._num_channels = channels
    c._sample_rate_hz = 30000
    c._active_channels = [0]
    c._band_flags = {i: {"high": True} for i in range(channels)}
    c._native_names = [f"{chr(65 + i // 128)}-{i % 128:03}" for i in range(channels)]
    c._rebuild_layout()
    sent = Counter()
    elapsed = 0.0
    answers = []

    class Minute(Event):
        def wait(self, timeout: float) -> bool:
            """Omit network time, giving the fastest possible rate."""
            nonlocal elapsed
            elapsed += timeout
            return elapsed > 60

    def respond(commands: list[str]) -> None:
        """Return one protocol marker per observed get."""
        assert all(cmd.startswith("get ") for cmd in commands)
        sent.update(commands)
        answers[:] = [(cmd.split()[-1].split(".")[-1], "true") for cmd in commands]

    c._stop_event = Minute()
    c._send_commands = respond
    c._read_return_markers = lambda count, deadline: answers
    c._layout_loop()
    assert c.last_error is None
    assert 0 < sent.total() <= 4800
    assert len(sent) == channels + 1
    assert min(sent.values()) >= 4


def test_persistent_swap_waits_for_every_word() -> None:
    """Moving a preceding word in another slice must not relabel a selected HIGH."""
    outputs = tuple((i, "high") for i in range(64))
    with _running_client(channels_per_port=(65,), pre_enable=outputs) as (server, _):
        c = _make_client(server)
        queries = []
        handle = server._handle_command

        def record(cmd: str, conn: socket.socket) -> None:
            """Observe real emitted monitor traffic."""
            queries.append(cmd)
            handle(cmd, conn)

        try:
            c.connect()
            c.set_active_waveform_channels([60])
            c.start_acquisition()
            server._handle_command = record
            assert _collect_blocks(c, timeout=2)
            assert len(queries) < 100
            assert queries.index("get runmode") <= 24
            with server.lock:
                server.flags[0, "high"] = False
                server.flags[64, "high"] = True
            assert _wait_until(lambda: c.rx_stats()["layout_changes"] == 1, 1.8)
            blocks = _collect_blocks(c, timeout=2)
            assert blocks and c.rx_stats()["layout_gap_samples"] > 0
            for block in blocks:
                np.testing.assert_allclose(block.samples_uv, _expected_uv(60), atol=0.001)
        finally:
            c.disconnect()


def test_wide_quiet_tail_is_checked_before_peer_closes() -> None:
    """For large arrays, finish checking the last data while the server is still open."""
    outputs = tuple((i, "high") for i in range(384))
    with _running_client(channels_per_port=(128,) * 3, pre_enable=outputs) as (server, _):
        c = _make_client(server)
        pause = Event()
        release = Event()
        slots = server._slots

        def stop_after_burst() -> list[tuple[int, str]]:
            """Keep the socket open as a stopped replay would."""
            if pause.is_set():
                release.wait(6)
            return slots()

        server._slots = stop_after_burst
        try:
            c.connect()
            c.start_acquisition()
            assert _wait_until(lambda: c._pending_blocks.size >= 550, 4)
            pause.set()
            blocks = []

            def drained() -> bool:
                """Read at the normal consumer boundary."""
                blocks.extend(c.poll_waveform_blocks(128))
                return bool(blocks) and not (c._pending_blocks.size or c._waveform_buffer.size)

            assert _wait_until(drained, 2.5)
            assert not c.get_dropped_count()
            assert [b.timestamp_start for b in blocks] == list(range(0, len(blocks)*128, 128))
            assert blocks[-1].timestamp_start + 128 == c.rx_stats()["received_sample"]
        finally:
            release.set()
            c.disconnect()
