"""A-01. Protect every physical word without scanning disabled outputs per round."""

import socket
import threading
import time

import numpy as np
import pytest
from test_rhx_client import (
    _collect_blocks,
    _expected_uv,
    _make_client,
    _running_client,
    _wait_until,
)

from intan_realtime_sorter.io.rhx_client import RHXClient, waveform_block_dtype


def test_steady_checks_only_query_words_actually_streamed() -> None:
    """Unobserved HIGH and LOW shift positions too, but disabled words never need polling."""
    outputs = ((2, "low"), (12, "high"), (639, "high"))
    with _running_client(pre_enable=outputs) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.set_active_waveform_channels([12])
            client.start_acquisition()
            seen = []
            handle = server._handle_command

            def record(command: str, sock: socket.socket) -> None:
                """Count all queries on the wire until the first release."""
                if command != "get runmode":
                    seen.append(command.lower())
                handle(command, sock)

            server._handle_command = record
            assert _collect_blocks(client, timeout=3)
            assert sorted(seen) == [
                "get a-002.tcpdataoutputenabledlow",
                "get a-012.tcpdataoutputenabledhigh",
                "get e-127.tcpdataoutputenabledhigh",
            ]
        finally:
            client.disconnect()


@pytest.mark.parametrize("band", ["low", "high"])
def test_unselected_output_moves_across_selected_high(band: str) -> None:
    """The selected HIGH stays on, even though its position changes."""
    with _running_client(
        channels_per_port=(4,), pre_enable=((0, band), (1, "high"))
    ) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.set_active_waveform_channels([1])
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            with server.lock:
                server.flags[0, band] = False
                server.flags[3, band] = True
            assert _wait_until(lambda: client.rx_stats()["layout_changes"] == 1, 2)
            blocks = _collect_blocks(client, timeout=2)
            assert blocks and client.rx_stats()["layout_gap_samples"] > 0
            for block in blocks:
                assert block.channel_indices.tolist() == [1]
                np.testing.assert_allclose(block.samples_uv, _expected_uv(1), atol=0.001)
        finally:
            client.disconnect()


def test_added_word_without_disabling_an_output_reloads_layout() -> None:
    """An extra leading word changes the stride without turning any old flag off."""
    with _running_client(channels_per_port=(4,), pre_enable=((1, "high"),)) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            with server.lock:
                server.flags[0, "low"] = True
            assert _wait_until(lambda: client.rx_stats()["layout_changes"] == 1, 2)
            after = _collect_blocks(client, timeout=2)
            assert after and client.rx_stats()["gap_samples"] > 0
            for block in after:
                np.testing.assert_allclose(block.samples_uv, _expected_uv(1), atol=0.001)
        finally:
            client.disconnect()


@pytest.mark.parametrize("read_only", [True, False])
def test_local_switch_preserves_confirmed_backlog(read_only: bool) -> None:
    """The consumer must still get the first block and its original channel."""
    with _running_client(
        channels_per_port=(3,), pre_enable=((0, "high"), (2, "high"))
    ) as (_, client):
        client.config.read_only = read_only
        client.connect()
        client.set_active_waveform_channels([0])
        client.start_acquisition()
        assert _wait_until(lambda: client.rx_stats()["waveform_ring"] > 0, 2)
        client.set_active_waveform_channels([2])
        first = client.poll_waveform_blocks(1)
        assert first and first[0].timestamp_start == 0
        assert first[0].channel_indices.tolist() == [0]
        np.testing.assert_allclose(first[0].samples_uv, _expected_uv(0), atol=0.001)


def test_read_only_reselection_keeps_split_frame_and_queued_tail() -> None:
    """Switch with half a frame in the decoder and the rest waiting in the raw queue."""
    client = RHXClient()
    client._connected = client._running = True
    client._num_channels = 2
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}, 1: {"high": True}}
    client._sample_rate_hz = 30000
    client._rebuild_layout()
    data = np.zeros(2, dtype=waveform_block_dtype(2))
    data["magic"] = 0x2EF07A08
    data["frames"]["timestamp"] = np.arange(256).reshape(2, 128)
    data["frames"]["words"] = [32770, 32778]
    payload = data.tobytes()
    entered, release = threading.Event(), threading.Event()
    consume = client._consume_waveform

    def hold(buf: bytearray) -> None:
        """Stop the decoder after storing the first half."""
        consume(buf)
        entered.set()
        release.wait(2)

    client._consume_waveform = hold
    thread = threading.Thread(target=client._waveform_decode_loop)
    thread.start()
    try:
        q = client._waveform_raw_queue
        client._enqueue_raw(q, payload[:500], "波形")
        assert entered.wait(1)
        client._enqueue_raw(q, payload[500:800], "波形")
        client.set_active_waveform_channels([1])
        client._enqueue_raw(q, payload[800:], "波形", client._layout_epoch)
        release.set()
        assert _wait_until(lambda: client._pending_blocks.size > 0, 1)
        blocks = client._pending_blocks.pop_all()
        assert [b.timestamp_start for b in blocks] == [0, 128]
        assert client.rx_stats()["waveform_resync_bytes"] == 0
        for block in blocks:
            assert block.channel_indices.tolist() == [1]
            np.testing.assert_allclose(block.samples_uv, _expected_uv(1), atol=0.001)
    finally:
        release.set()
        client._stop_event.set()
        thread.join()


@pytest.mark.parametrize("read_only", [True, False])
def test_stop_interrupts_slow_layout_reply(read_only: bool) -> None:
    """Stop must not wait for an unresponsive monitor or abandon a live reader."""
    with _running_client(channels_per_port=(4,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        client.config.read_only = read_only
        blocked, release = threading.Event(), threading.Event()
        handle = server._handle_command

        def stall(command: str, conn: socket.socket) -> None:
            """Hold the terminator so part of this reply is already buffered."""
            if command == "get runmode":
                blocked.set()
                release.wait(1.5)
            handle(command, conn)

        try:
            client.connect()
            client.start_acquisition()
            monitor = client._layout_thread
            server._handle_command = stall
            assert blocked.wait(2)
            start = time.monotonic()
            client.stop_acquisition()
            assert time.monotonic() - start < 0.8
            assert not monitor.is_alive()
            release.set()
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            client.disconnect()
            assert not client.rx_stats()["restore_failures"]
            assert server._slots() == [(0, "high")]
        finally:
            release.set()
            client.disconnect()


def test_stop_does_not_wait_for_busy_command_lock() -> None:
    """A separate command owner must not keep the monitoring thread alive at shutdown."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        stopping = threading.Thread(target=client.stop_acquisition)
        try:
            client.connect()
            with client._command_lock:
                client.start_acquisition()
                monitor = client._layout_thread
                time.sleep(client.config.layout_poll_interval_s + 0.1)
                stopping.start()
                stopping.join(0.6)
                assert not monitor.is_alive()
        finally:
            if stopping.is_alive():
                stopping.join(2)
            client.disconnect()
