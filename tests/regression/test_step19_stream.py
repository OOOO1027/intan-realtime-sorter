"""Bound lock traffic without changing RHX clocks, byte recovery or eviction counts."""

import struct
from threading import Lock

import numpy as np
import pytest

from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.io import rhx_client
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


def test_spike_batch_clock_matches_individual_packets() -> None:
    """Skip per-event expansion only for batches that cannot cross a clock boundary."""
    packet = struct.Struct("<I5sIB")

    class CheckedClient(RHXClient):
        expansions = 0

        def _expand_tick(self, tick: int, reference: int) -> tuple[int, bool]:
            self.expansions += 1
            return super()._expand_tick(tick, reference)

    cases = [
        (0, 500, 0, None, [127, 0, 33, 1]),
        (500, 0, 0, None, [511, 512, 384, 513]),
        (0, 0, 0, None, [2**31 - 1, 2**31, 2**31 + 5]),
        (2**32 - 1, 2**32, 0, None, [1, 2**32 - 1, 3]),
        (500, 1024, 0, None, [373, 372, 502]),
        (10, 50, 144, 143, [5, 145, 15]),
    ]
    for maximum, wave, prior, before, ticks in cases:
        batch, single = CheckedClient(), RHXClient()
        for c in (batch, single):
            c._sample_rate_hz = 30000
            c._raw_name_to_index = {b"A-000": 0}
            c._max_spike_sample = maximum
            c._next_sample = wave
            c._previous_end = prior
            c._spike_before_wave_reset = before
        raw = bytearray()
        expected = []
        for tick in ticks:
            raw.extend(packet.pack(0x3AE2710F, b"A-000", tick, 1))
            expected.append(single._stamp_spike(tick))
        batch._consume_spikes(raw)
        assert [(clock, ev.timestamp) for clock, ev in batch.poll_clocked_events()] == expected
        assert batch._max_spike_sample == single._max_spike_sample
        assert batch._previous_end == single._previous_end
        assert batch._spike_before_wave_reset == single._spike_before_wave_reset
        assert batch._spike_rewound == single._spike_rewound
        if wave == 500:
            assert batch.expansions == 0


def test_voltage_conversion_before_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Convert both bands once outside the shared lock and reject stale layouts."""
    client = RHXClient()
    client._sample_rate_hz = 30000
    client._num_channels = 2
    client._active_channels = [1, 0]
    client._band_flags = {0: {"high": True}, 1: {"high": True, "wide": True}}
    client._rebuild_layout()
    data = np.zeros(1, dtype=rhx_client.waveform_block_dtype(3))
    data["magic"] = 0x2EF07A08
    ticks = np.arange(128, dtype=np.uint32) + np.uint32(2**32 - 32)
    ticks[64:] += 2
    data["frames"]["timestamp"] = ticks
    counts = np.arange(128 * 3, dtype=np.uint16).reshape(128, 3) * 171
    data["frames"]["words"] = counts
    calls = []
    convert = rhx_client.adc_counts_to_uv

    def measured(raw: np.ndarray, offset: int, scale: float) -> np.ndarray:
        calls.append(client._publish_lock.locked())
        if len(calls) == 3:
            client._layout_epoch += 1
        return convert(raw, offset, scale)

    monkeypatch.setattr(rhx_client, "adc_counts_to_uv", measured)
    client._consume_waveform(bytearray(data.tobytes()))
    blocks = client.poll_waveform_blocks()
    assert [b.timestamp_start for b in blocks] == [2**32 - 32, 2**32 + 34]
    assert client.rx_stats()["timestamp_gap_samples"] == 2
    expected = (counts.T.astype(np.float32) - np.float32(32768)) * np.float32(0.195)
    high = np.hstack([b.samples_uv for b in blocks])
    wide = np.hstack([b.raw_samples_uv for b in blocks])
    assert high.tobytes() == expected[[2, 0]].tobytes()
    assert wide.tobytes() == expected[[1, 0]].tobytes()
    assert calls == [False, False]
    client._consume_waveform(bytearray(data.tobytes()))
    assert client.poll_waveform_blocks() == []
    assert client._next_sample == 2**32 + 98


def test_realtime_limits_restore_on_last_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the caller's settings on failure and after overlapping client sessions."""
    import gc
    from contextlib import ExitStack
    from types import SimpleNamespace

    import threadpoolctl

    class Pool:
        threads = 8

        def select(self, *, prefix: str) -> "Pool":
            assert prefix == "vcomp"
            return self

        def limit(self, *, limits: int) -> "Pool":
            assert self.threads == 8
            self.threads = limits
            return self

        def restore_original_limits(self) -> None:
            self.threads = 8

    pool = Pool()
    monkeypatch.setattr(threadpoolctl, "ThreadpoolController", lambda: pool)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(rhx_client, "sys", SimpleNamespace(platform="win32"), raising=False)
    old = gc.get_threshold()
    with ExitStack() as cleanup:
        cleanup.callback(gc.set_threshold, *old)
        gc.set_threshold(700, 10, 10)
        first = cleanup.enter_context(ExitStack())
        first.enter_context(rhx_client._receiver_limits())
        assert pool.threads == 1 and gc.get_threshold() == (16384, 10, 10)
        with pytest.raises(ValueError, match="layout"):
            with rhx_client._receiver_limits():
                first.close()
                assert pool.threads == 1 and gc.get_threshold()[0] == 16384
                raise ValueError("layout")
        assert gc.get_threshold() == (700, 10, 10)
        assert pool.threads == 8
        # 采集前显式配置的资源上限、采集中用户另设的新值都要保留。
        monkeypatch.setenv("OMP_NUM_THREADS", "8")
        gc.set_threshold(900, 5, 2)
        with rhx_client._receiver_limits():
            assert gc.get_threshold() == (900, 5, 2) and pool.threads == 8
        gc.set_threshold(700, 10, 10)
        with rhx_client._receiver_limits():
            gc.set_threshold(2500, 8, 2)
        assert gc.get_threshold() == (2500, 8, 2)


def test_decoders_release_buffer_with_live_stack_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sampler retaining a decoder frame must not prevent the next buffer resize."""
    import sys

    client = RHXClient()
    client._sample_rate_hz = 30000
    client._num_channels = 1
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}}
    client._raw_name_to_index = {b"A-000": 0}
    client._rebuild_layout()
    data = np.zeros(1, dtype=rhx_client.waveform_block_dtype(1))
    data["magic"] = 0x2EF07A08
    data["frames"]["timestamp"] = np.arange(128)
    wave = bytearray(data.tobytes())
    events = bytearray(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 100, 1))
    frames = []
    read = np.frombuffer

    def observed(*args: object, **kwargs: object) -> np.ndarray:
        frames.append(sys._getframe(1))
        return read(*args, **kwargs)

    monkeypatch.setattr(np, "frombuffer", observed)
    client._consume_waveform(wave)
    client._consume_spikes(events)
    assert len(frames) >= 2 and not wave and not events
    assert client.poll_waveform_blocks()[0].timestamp_start == 0
    assert client.poll_spike_events()[0].timestamp == 100


def test_brief_consumer_pause_does_not_evict_spikes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use idle raw queue space during a pause but keep eviction under sustained load."""
    client = RHXClient(RHXConnectionConfig(spike_buffer_capacity=2))
    client._raw_name_to_index = {b"A-000": 0}
    client._running = True

    def packet(tick: int) -> bytearray:
        return bytearray(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", tick, 1))

    client._consume_spikes(packet(1))
    assert client.poll_spike_events()[0].timestamp == 1
    client._consume_spikes(packet(2) + packet(3))
    polled = []

    def drain(timeout: float) -> bool:
        assert not client._publish_lock.locked()
        assert timeout <= 0.01
        polled.extend(client.poll_spike_events(1))
        return False

    monkeypatch.setattr(client._stop_event, "wait", drain)
    client._consume_spikes(packet(4))
    assert [s.timestamp for s in polled] == [2]
    assert client._spike_buffer.dropped_count == 0
    q = client._spike_raw_queue
    for _ in range(q.maxsize - 1):
        client._enqueue_raw(q, bytes(packet(6)), "Spike")
    client._consume_spikes(packet(5))
    assert [s.timestamp for s in client.poll_spike_events()] == [4, 5]
    assert client._spike_buffer.dropped_count == 1
    assert q.qsize() == q.maxsize - 1


def test_wave_release_gives_spikes_a_turn_without_skipping_blocks() -> None:
    """Yield between waveform batches under pressure and drain the full tail on stop."""
    client = RHXClient()
    client._num_channels = 1
    client._sample_rate_hz = 30000
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}}
    client._raw_name_to_index = {b"A-000": 0}
    client._rebuild_layout()
    data = np.zeros(128, dtype=rhx_client.waveform_block_dtype(1))
    data["magic"] = 0x2EF07A08
    data["frames"]["timestamp"] = np.arange(128 * 128).reshape(128, 128)
    client._consume_waveform(bytearray(data.tobytes()))
    packet = struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 100, 1)
    client._consume_spikes(bytearray(packet * 8192))
    client._running = True
    out = client.poll_waveform_blocks(32)
    assert len(out) == 8
    assert len(client.poll_spike_events()) == 4096
    out.extend(client.poll_waveform_blocks(32))
    assert len(out) == 24
    out.extend(client.poll_waveform_blocks(2))
    assert len(out) == 26
    assert len(client.poll_spike_events()) == 4096
    out.extend(client.poll_waveform_blocks(32))
    assert len(out) == 58
    client._consume_spikes(bytearray(packet * 8192))
    client._running = False
    out.extend(client.poll_waveform_blocks(70))
    assert [b.timestamp_start for b in out] == list(range(0, 128 * 128, 128))
    assert len(client.poll_spike_events(8192)) == 8192
    assert client.get_dropped_count() == client._spike_buffer.dropped_count == 0


@pytest.mark.parametrize("wave,pending,spikes,expected", [
    (256, 0, 8192, 32), (400, 0, 10000, 32), (64, 256, 8192, 32),
    (64, 400, 4096, 32), (255, 255, 4096, 16), (255, 255, 8192, 8),
])
def test_wave_queue_pressure(wave: int, pending: int, spikes: int, expected: int) -> None:
    """Only yield to spikes while both waveform queues have room."""
    client = RHXClient(RHXConnectionConfig(waveform_buffer_capacity=512))
    client._raw_name_to_index = {b"A-000": 0}
    client._consume_spikes(bytearray(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 1, 1) * spikes))
    uv = np.zeros((1, 128), dtype=np.float32)
    block = rhx_client._ClockedBlock(
        0, 30000, np.array([0], dtype=np.int32), uv, clock_id=0, raw_samples_uv=uv,
        wide_channels=(), rail_uv=client._rail_uv,
    )
    client._waveform_buffer.push_many([block] * wave)
    client._pending_blocks.push_many([block] * pending)
    client._running = True
    assert len(client.poll_clocked_waveforms(32)) == expected


def test_stop_accounts_for_raw_tails() -> None:
    """Account for every queued byte even if the event consumer has stopped."""
    client = RHXClient(RHXConnectionConfig(spike_buffer_capacity=1))
    client._raw_name_to_index = {b"A-000": 0}
    packet = struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 1, 1)
    client._consume_spikes(bytearray(packet))
    initial = client._spike_buffer.total_pushed
    client._running = True
    for count in (1, 3):
        client._enqueue_raw(client._spike_raw_queue, packet * count, "Spike")
        client._enqueue_raw(client._waveform_raw_queue, bytes(count * 33), "波形")
    client.stop_acquisition()
    client.stop_acquisition()
    stats = client.rx_stats()
    decoded = client._spike_buffer.total_pushed - initial
    assert stats["spike_raw_dropped_bytes"] + decoded * 14 == 56
    assert stats["waveform_raw_dropped_bytes"] == 132
    assert client._spike_raw_queue.empty() and client._waveform_raw_queue.empty()


def test_stream_failure_ends_spike_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail during the first wait while the stop event remains clear."""
    import time

    client = RHXClient(RHXConnectionConfig(spike_buffer_capacity=1))
    client._raw_name_to_index = {b"A-000": 0}
    packet = struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 1, 1)
    client._consume_spikes(bytearray(packet))
    client._running = True
    failed = []
    wait = client._stop_event.wait

    def interrupt(timeout: float) -> bool:
        if not failed:
            client._stream_failed(client.config.spike_port, "disconnected")
            failed.append(time.monotonic())
        return wait(timeout)

    monkeypatch.setattr(client._stop_event, "wait", interrupt)
    client._last_spike_poll = time.monotonic()
    client._consume_spikes(bytearray(packet))
    assert failed and time.monotonic() - failed[0] < 0.1
    assert client._spike_buffer.dropped_count == 1


def test_empty_spikes_skip_publication() -> None:
    """Ignore zero IDs without touching the publication or event locks."""
    client = RHXClient()
    client._running = True
    client._raw_name_to_index = {b"A-000": 0}
    publish = client._publish_lock = _MeasuredLock()
    ring = client._spike_buffer._lock = _MeasuredLock()
    raw = bytearray(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 1, 0) * 256)
    client._consume_spikes(raw)
    assert not raw and (publish.calls, ring.calls) == (0, 0)


@pytest.mark.parametrize("stage", ["construct", "select", "limit", "restore"])
@pytest.mark.parametrize("layout", [False, True])
def test_windows_pool_failure(
    stage: str, layout: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Keep monitoring and balance the receiver count on runtime library failures."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import threadpoolctl

    controller = Mock()
    pool = controller.return_value
    limit = pool.select.return_value.limit
    target = {
        "construct": controller, "select": pool.select, "limit": limit,
        "restore": limit.return_value.restore_original_limits,
    }[stage]
    target.side_effect = RuntimeError(stage)
    monkeypatch.setattr(threadpoolctl, "ThreadpoolController", controller)
    monkeypatch.setattr(rhx_client, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    if layout:
        client = RHXClient()
        scan = Mock(return_value=([[]], 0.01))
        monkeypatch.setattr(client, "_scan_plan", scan)
        client._stop_event.set()
        client._layout_loop()
        scan.assert_called_once()
    else:
        with rhx_client._receiver_limits():
            assert rhx_client._receiver_count == 1
    target.assert_called_once()
    assert rhx_client._receiver_count == 0
    assert any(record.exc_info and record.exc_info[1] is target.side_effect
               for record in caplog.records)


def test_stop_counts_split_event_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count a partial event already taken from the raw queue exactly once."""
    client = RHXClient()
    client._raw_name_to_index = {b"A-000": 0}
    packet = struct.pack("<I5sIB", 0x3AE2710F, b"A-000", 1, 1)
    client._enqueue_raw(client._spike_raw_queue, packet + packet[:5], "Spike")
    client._enqueue_raw(client._spike_raw_queue, packet[5:], "Spike")
    consume = client._consume_spikes

    def stop_after_chunk(buffer: bytearray) -> None:
        consume(buffer)
        client._stop_event.set()

    monkeypatch.setattr(client, "_consume_spikes", stop_after_chunk)
    client._spike_decode_loop()
    client.stop_acquisition()
    assert client._spike_buffer.total_pushed == 1
    assert client.rx_stats()["spike_raw_dropped_bytes"] == 14
