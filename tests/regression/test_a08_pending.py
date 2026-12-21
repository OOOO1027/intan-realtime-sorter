"""A-08. Confirmed delivery, pending evictions and gap accounting."""

import threading
import time

import numpy as np
from test_rhx_client import _collect_blocks, _make_client, _running_client, _wait_until

from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.io.rhx_client import RHXClient, waveform_block_dtype


def _pending_client() -> RHXClient:
    client = RHXClient()
    client._connected = client._running = True
    client._num_channels = 1
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}}
    client._sample_rate_hz = 30000
    client._rebuild_layout()
    return client


def _feed(client: RHXClient, starts: list[int]) -> None:
    data = np.zeros(len(starts), dtype=waveform_block_dtype(1))
    data["magic"] = 0x2EF07A08
    data["frames"]["timestamp"] = np.array(starts)[:, None] + np.arange(128)
    client._consume_waveform(bytearray(data.tobytes()))


def test_timestamp_jump_and_discard_merge_in_time_order() -> None:
    """Jump first, discard older and newer pending samples afterwards."""
    client = _pending_client()
    _feed(client, [128, 384])
    client.stop_acquisition()
    stats = client.rx_stats()
    assert stats["gap_samples"] == 384
    assert stats["timestamp_gap_samples"] == 128
    assert stats["layout_gap_samples"] == 256
    assert stats["gap_intervals"] == [(128, 512)]


def test_stats_cannot_read_half_a_gap_update() -> None:
    """Hold the writer in the middle of adding a layout gap while a reader enters."""
    client = RHXClient()
    started = threading.Event()
    done = threading.Event()
    result = {}

    def read() -> None:
        """Take a diagnostic snapshot from a second thread."""
        started.set()
        result.update(client.rx_stats())
        done.set()

    with client._publish_lock:
        client._gap_samples = 128
        reader = threading.Thread(target=read)
        reader.start()
        assert started.wait(1)
        done.wait(0.1)
        client._layout_gap_samples = 128
        client._gap_intervals.append((0, 128))
        client._layout_changes = 1
    reader.join(1)
    assert done.is_set()
    assert result["timestamp_gap_samples"] == 0
    assert result["layout_changes"] == 1
    assert result["gap_samples"] == result["layout_gap_samples"] == 128
    assert result["gap_intervals"] == [(0, 128)]


def test_pending_overwrite_counts_lost_blocks_and_exact_samples() -> None:
    """A full pending ring must report both the missing times and block count."""
    client = _pending_client()
    client._pending_blocks = BoundedRingBuffer(2)
    _feed(client, [0, 128, 256, 384])
    stats = client.rx_stats()
    assert stats["pending_dropped_blocks"] == 2
    assert stats["waveform_dropped_blocks"] == 0
    assert client.get_dropped_count() == 2
    assert stats["gap_samples"] == stats["layout_gap_samples"] == 256
    assert stats["gap_intervals"] == [(0, 256)]
    assert stats["connection_state"] == "部分数据流中断"
    assert "待确认" in stats["stream_error"]


def test_pending_loss_revokes_normal_even_with_recent_delivery() -> None:
    """Overflow while raw data are still arriving after a verified first release."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            assert client.connection_state == "正常"
            with client._command_lock:
                with client._publish_lock:
                    client._pending_blocks = BoundedRingBuffer(2)
                assert _wait_until(lambda: client.rx_stats()["pending_dropped_blocks"] > 0, 1)
                assert client.connection_state == "部分数据流中断"
                assert str(server.wave_port) in client.rx_stats()["stream_error"]
        finally:
            client.disconnect()


def test_raw_traffic_cannot_mask_two_seconds_without_release() -> None:
    """Back up the command port while the waveform socket remains productive."""
    with _running_client(
        channels_per_port=(2,), sample_rate=10000, pre_enable=((0, "high"),)
    ) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            with client._command_lock:
                before = client.rx_stats()["waveform_bytes"]
                assert _wait_until(lambda: client.connection_state != "正常", 2.4)
                stats = client.rx_stats()
                assert stats["waveform_bytes"] > before
                assert not stats["pending_dropped_blocks"]
                assert stats["connection_state"] == "部分数据流中断"
                assert str(server.wave_port) in stats["stream_error"]
        finally:
            client.disconnect()


def test_quiet_waveform_socket_times_out_and_recovers() -> None:
    """Two seconds of silence is different from an EOF, and data may resume."""
    with _running_client(channels_per_port=(2,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        release = threading.Event()
        slots = server._slots

        def pause() -> list[tuple[int, str]]:
            """Keep the socket open without new blocks."""
            release.wait(5)
            return slots()

        try:
            client.connect()
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            server._slots = pause
            start = time.monotonic()
            assert _wait_until(lambda: client.connection_state == "部分数据流中断", 3)
            assert time.monotonic() - start >= 1.9
            assert str(server.wave_port) in client.rx_stats()["stream_error"]
            release.set()
            assert _wait_until(lambda: client.connection_state == "正常", 2)
        finally:
            release.set()
            client.disconnect()


def test_slow_checks_reserve_space_for_two_scans() -> None:
    """The 2x test stream must survive the preceding and current slow query."""
    with _running_client(channels_per_port=(1,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        reply = server._reply_for_channel

        def slow(channel: int, item: str) -> str:
            """Model a slow but valid get, below the command timeout."""
            if item == "tcpdataoutputenabledhigh":
                time.sleep(0.8)
            return reply(channel, item)

        try:
            client.connect()
            server._reply_for_channel = slow
            client.start_acquisition()
            first = _collect_blocks(client, timeout=2)
            second = _collect_blocks(client, timeout=2)
            assert first and second
            assert second[0].timestamp_start == first[-1].timestamp_start + 128
            assert not client.rx_stats()["pending_dropped_blocks"]
        finally:
            client.disconnect()


def test_pending_loss_reaches_ui_even_when_no_events_or_blocks_are_released() -> None:
    """When only raw waveforms arrive the status bar still needs an up-to-date count."""
    from intan_realtime_sorter.ui.state import UIStateStore
    from intan_realtime_sorter.ui.worker import AcquisitionWorker

    with _running_client(channels_per_port=(1,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        worker = AcquisitionWorker(UIStateStore(1))
        try:
            worker.connect(client)
            with client._command_lock:
                worker.start_acquisition()
                with client._publish_lock:
                    client._pending_blocks = BoundedRingBuffer(2)
                assert _wait_until(lambda: client.rx_stats()["pending_dropped_blocks"] > 0, 1)
                assert _wait_until(lambda: worker.state.get_status_snapshot().dropped_count > 0, 1)
                assert not worker.state.get_status_snapshot().running
        finally:
            worker.disconnect()
