"""Bound lock traffic without changing RHX clocks, byte recovery or eviction counts."""

import struct
from threading import Lock

from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.io.rhx_client import RHXClient, RHXConnectionConfig


class _MeasuredLock:
    def __init__(self) -> None:
        self.lock = Lock()
        self.calls = 0

    def __enter__(self) -> None:
        self.lock.acquire()
        self.calls += 1

    def __exit__(self, *args: object) -> None:
        self.lock.release()


def test_burst_eviction_and_interleaved_reads() -> None:
    """Count both overwritten old items and overflow within a single burst."""
    ring = BoundedRingBuffer[int](3)
    ring.push(1)
    ring.push_many([2, 3, 4])
    assert (ring.total_pushed, ring.dropped_count, ring.pop_all(1)) == (4, 1, [2])
    ring.push_many([])
    ring.push_many([5, 6, 7, 8, 9])
    assert (ring.total_pushed, ring.dropped_count, ring.pop_all()) == (9, 5, [7, 8, 9])


def test_burst_cost_and_clock_boundaries() -> None:
    """Keep batched publication cheap even with wrap, unknown names and a partial tail."""
    client = RHXClient(RHXConnectionConfig(spike_buffer_capacity=255))
    client._sample_rate_hz = 30000
    client._raw_name_to_index = {b"A-000": 0, b"H-127": 1023}
    packet = struct.Struct("<I5sIB")
    magic = 0x3AE2710F
    raw = bytearray()
    for i in range(256):
        raw.extend(packet.pack(magic, b"H-127" if i % 2 else b"A-000", (i - 128) % 2**32, 3))
    raw[14:14] = packet.pack(magic, b"X-999", 8, 1) + packet.pack(magic, b"A-000", 4, 0)
    tail = packet.pack(magic, b"A-000", 0, 2)
    raw.extend(tail[:11])
    publish = client._publish_lock = _MeasuredLock()
    enqueue = client._spike_buffer._lock = _MeasuredLock()
    client._consume_spikes(raw)
    calls = publish.calls, enqueue.calls
    assert raw == tail[:11]
    assert client.rx_stats()["spike_unknown_events"] == 1
    assert client.rx_stats()["spike_dropped_events"] == 1
    assert client._spike_buffer.total_pushed == 256
    rows = client.poll_clocked_events()
    assert [(c, e.timestamp, e.channel_index, e.spike_id) for c, e in rows] == [
        (0, (1 << 32) - 128 + i, 1023 if i % 2 else 0, 3) for i in range(1, 256)
    ]
    raw.extend(tail[11:] + packet.pack(magic, b"A-000", 256, 1))
    client._consume_spikes(raw)
    assert [(c, e.timestamp) for c, e in client.poll_clocked_events()] == [
        (0, 1 << 32), (0, (1 << 32) + 256)
    ]
    # 256 条最多各取 8 次锁，允许每组 32 至 128 条。
    assert max(calls) <= 8, calls
