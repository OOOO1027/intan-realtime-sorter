"""A-08. Byte, block, event and sample counters must stay independent."""

import struct

import numpy as np

from intan_realtime_sorter.io.rhx_client import RHXClient, RHXConnectionConfig, waveform_block_dtype


def test_loss_sources_and_units_are_separate() -> None:
    """Cause different losses on both streams, including a jump inside a frame."""
    client = RHXClient(RHXConnectionConfig(waveform_buffer_capacity=2, spike_buffer_capacity=2))
    client._num_channels = 1
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}}
    client._raw_name_to_index = {b"A-000": 0}
    client._rebuild_layout()

    for q, label, payload in (
        (client._waveform_raw_queue, "波形", b"x"),
        (client._spike_raw_queue, "Spike", b"abc"),
    ):
        for _ in range(q.maxsize + 1):
            client._enqueue_raw(q, payload, label)
    assert client.get_dropped_count() == 0

    data = np.zeros(3, dtype=waveform_block_dtype(1))
    data["magic"] = 0x2EF07A08
    ticks = np.arange(384)
    ticks[128:] += 7
    ticks[192:] += 11
    data["frames"]["timestamp"] = ticks.reshape(3, 128)
    client._consume_waveform(bytearray(b"noise" + data.tobytes()))
    payload = b"".join(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", t, 1) for t in range(6))
    client._consume_spikes(bytearray(b"junk" + payload))
    stats = client.rx_stats()
    assert stats.get("waveform_raw_dropped_bytes") == 1
    assert stats["spike_raw_dropped_bytes"] == 3
    assert stats["waveform_resync_bytes"] == 5
    assert stats["spike_resync_bytes"] == 4
    assert stats["waveform_dropped_blocks"] == 2
    assert stats["spike_dropped_events"] == 4
    assert stats["gap_samples"] == 18
    assert stats["gap_intervals"] == [(128, 135), (199, 210)]
    assert [b.timestamp_start for b in client.poll_waveform_blocks()] == [210, 274]
    assert [e.timestamp for e in client.poll_spike_events()] == [4, 5]


def test_eviction_cannot_complete_a_partial_spike_with_unrelated_bytes() -> None:
    """Never splice the old channel name to the next message's timestamp."""
    import queue
    import threading

    from test_rhx_client import _wait_until

    client = RHXClient()
    client._raw_name_to_index = {b"A-000": 0, b"A-001": 1}
    client._spike_raw_queue = q = queue.Queue(maxsize=1)
    reader = threading.Thread(target=client._spike_decode_loop)
    entered, release = threading.Event(), threading.Event()
    consume = client._consume_spikes

    def hold(buffer: bytearray) -> None:
        """Hold a nine-byte header while the rest of the event is overwritten."""
        if not entered.is_set():
            entered.set()
            release.wait(3)
        consume(buffer)

    client._consume_spikes = hold
    packet = struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 12, 1)
    reader.start()
    try:
        client._enqueue_raw(q, packet[:9], "Spike")
        assert entered.wait(2)
        client._enqueue_raw(q, packet[9:], "Spike")
        client._enqueue_raw(q, struct.pack("<I5sIB", 0x3AE2710F, b"A-001", 42, 2), "Spike")
        release.set()
        assert _wait_until(lambda: client.rx_stats()["spike_ring"] > 0, timeout=2)
        events = client.poll_spike_events()
        assert [(e.channel_index, e.timestamp, e.spike_id) for e in events] == [(1, 42, 2)]
        assert client.rx_stats()["spike_raw_dropped_bytes"] == 5
        assert client.rx_stats()["spike_resync_bytes"] == 9
    finally:
        release.set()
        client._stop_event.set()
        reader.join()


def test_confirmed_batch_keeps_all_trace_points() -> None:
    """A burst of verified blocks must not be silently shortened for the trace."""
    from test_rhx_client import _wait_until

    from devtools.mock_source import MockDataSource
    from intan_realtime_sorter.core.types import WaveformBlock
    from intan_realtime_sorter.ui.state import UIStateStore
    from intan_realtime_sorter.ui.worker import AcquisitionWorker

    state = UIStateStore(1)
    worker = AcquisitionWorker(state)
    src = MockDataSource(num_channels=1)
    values = np.arange(32 * 128, dtype=np.float32)
    batch = [
        WaveformBlock(i, 30000, np.array([0], np.int32), values[None, i : i + 128])
        for i in range(0, values.size, 128)
    ]

    def once(max_blocks: int) -> list[WaveformBlock]:
        """Deliver exactly one confirmed burst."""
        result = batch[:max_blocks]
        del batch[:max_blocks]
        return result

    src.poll_waveform_blocks = once
    try:
        worker.connect(src)
        worker.start_acquisition()
        assert _wait_until(lambda: state.get_channel_trace_snapshot(0).samples_uv.size > 0)
        np.testing.assert_array_equal(
            state.get_channel_trace_snapshot(0, max_points=4096).samples_uv, values
        )
    finally:
        worker.disconnect()
