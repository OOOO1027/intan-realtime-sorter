"""A-06. Keep asynchronous RHX resets out of the wrong recording."""

import random
import struct

import pytest
from test_a06_rhx_ticks import _WRAP, _client, _spikes, _wave
from test_rhx_client import _running_client

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_spike_rewind_stays_pending_past_the_old_waveform_end() -> None:
    """Even a buffered old block must not claim a new event past the known end."""
    client = _client()
    state = UIStateStore(1)
    _wave(client, 0, 8)
    _spikes(client, 900, 50)
    _spikes(client, 1024, 1050)
    state.commit_batch(client.poll_waveform_blocks(), [], client.poll_clocked_events(), None, {})
    _wave(client, 1024)
    _spikes(client, 1600)
    state.commit_batch(client.poll_waveform_blocks(), [], client.poll_clocked_events(), None, {})
    report = state.statistics_copy()
    assert [s.timestamp_sample for s in report.epochs[0].events] == [900]
    assert [(s.clock_id, s.timestamp_sample) for s in report.pending] == [
        (None, 50), (None, 1024), (None, 1050), (None, 1600)
    ]
    assert client._max_spike_sample == 900

    _wave(client, 0)
    _spikes(client, 1151, 1152)
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [(None, 1151), (1, 1152)]


def test_spike_rewind_before_first_waveform_retires_waiting_events() -> None:
    """The first voltage can already belong to a different recording from event 900."""
    client = _client()
    state = UIStateStore(1)
    worker = AcquisitionWorker(state, "threshold_only")
    source = MockDataSource(num_channels=1)
    worker.connect(source)
    try:
        _spikes(client, 900)
        worker._ingest([], client.poll_clocked_events(), source, False)
        _spikes(client, 50)
        _wave(client, 0, 8)
        _spikes(client, 901)
        worker._ingest(
            client.poll_clocked_waveforms(), client.poll_clocked_events(), source, False
        )
        report = state.statistics_copy()
        (epoch,) = report.epochs
        assert [s.timestamp_sample for s in epoch.events if s.source == "rhx"] == [901]
        assert (epoch.clock_id, epoch.start_sample, epoch.end_sample) == (1, 0, 1024)
        assert {(s.clock_id, s.timestamp_sample) for s in report.pending} == {(0, 900), (None, 50)}
    finally:
        worker.disconnect()


def test_first_spike_after_high_half_reset_is_not_stamped_old() -> None:
    """A large positive cross-zero distance signals reset even without earlier spikes."""
    client = _client()
    _wave(client, 0x90000000)
    _spikes(client, 50, 0x90000040)
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
        (None, 50), (None, 0x90000040)
    ]
    assert client._max_spike_sample == -1
    _wave(client, 0)
    assert [c for c, _ in client.poll_clocked_waveforms()] == [0, 1]
    assert client.rx_stats()["gap_samples"] == 0


def test_restart_at_exact_counter_boundary_keeps_overlap() -> None:
    """Stopping exactly at 2**32 must not make reused ticks unambiguous."""
    with _running_client(channels_per_port=(1,), pre_enable=((0, "high"),)) as (_, client):
        client.config.read_only = True
        client.connect()
        client._band_flags = client._discover_band_flags()
        client._rebuild_layout()
        _wave(client, _WRAP - 128)
        client.stop_acquisition()
        client.start_acquisition()
        _spikes(client, 0, 50)
        assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
            (None, 0), (None, 50)
        ]


def test_random_interleavings_preserve_event_provenance() -> None:
    """Shuffle the ports, preserving TCP order within each, and count every packet once."""
    rng = random.Random(20261218)
    # 事件编号与来源独立于解码结果。两轮都出现 50 和 900，不能只比时间戳。
    spikes = [(0, 50), (0, 900), (1, 50), (1, 900), (1, 1050), (1, 1152), (1, 1260)]
    starts = [*range(768, 1152, 128), *range(0, 1280, 128)]
    for trial in range(200):
        client = _client()
        worker = AcquisitionWorker(UIStateStore(1), "threshold_only")
        source = MockDataSource(num_channels=1)
        worker.connect(source)
        try:
            _wave(client, 0, 6)
            _spikes(client, 50)
            order = [5001] * len(starts) + [5002] * (len(spikes) - 1)
            rng.shuffle(order)
            waves = iter(starts)
            events = enumerate(spikes[1:], 2)
            for i, port in enumerate(order):
                if port == 5001:
                    _wave(client, next(waves))
                else:
                    uid, (_, tick) = next(events)
                    packet = struct.pack("<I5sIB", 0x3AE2710F, b"A-000", tick, uid)
                    client._consume_spikes(bytearray(packet))
                if i == len(order) - 1 or rng.randrange(3) == 0:
                    worker._ingest(
                        client.poll_clocked_waveforms(), client.poll_clocked_events(), source, False
                    )
            worker.state.new_epoch("stop")
            report = worker.state.statistics_copy()
            assert [(e.clock_id, e.end_sample) for e in report.epochs] == [(0, 1152), (1, 1280)]
            seen = [(s.spike_id, s.timestamp_sample) for s in report.pending]
            for epoch in report.epochs:
                for event in epoch.events:
                    if event.source == "rhx":
                        uid = event.unit_or_spike_id
                        assert epoch.clock_id == spikes[uid - 1][0], (trial, order, event)
                        seen.append((uid, event.timestamp_sample))
            assert sorted(seen) == [(u, t) for u, (_, t) in enumerate(spikes, 1)], (trial, order)
        finally:
            worker.disconnect()


def test_delayed_old_spike_after_waveform_reset_does_not_require_another_reset() -> None:
    """The 900 to 50 transition can belong to the reset already observed on 5001."""
    client = _client()
    _wave(client, 0, 9)
    _wave(client, 0)
    _spikes(client, 900, 50)
    _wave(client, 128, 12)
    _spikes(client, 1151, 1152, 1600)
    assert [c for c, _ in client.poll_clocked_events()] == [None, None, None, 1, 1]


@pytest.mark.parametrize("first_port", [5001, 5002])
def test_second_spike_rewind_inside_overlap_still_waits_for_voltage(first_port: int) -> None:
    """After both ports reset, another rewind must protect even an ambiguous prefix."""
    client = _client()
    _wave(client, 0, 8)
    _spikes(client, 900)
    if first_port == 5001:
        _wave(client, 0, 8)
        _spikes(client, 50)
    else:
        _spikes(client, 50)
        _wave(client, 0, 8)
    _spikes(client, 900, 50, 1050)
    _wave(client, 1024)
    _wave(client, 0)
    _spikes(client, 1152)
    assert [c for c, _ in client.poll_clocked_events()] == [0, None, None, None, None, 2]


def test_first_waveform_after_high_half_spike_recognizes_cross_zero_reset() -> None:
    """A large reset is also detectable when 5001 first appears after a high event."""
    client = _client()
    _spikes(client, 0x90000000)
    _wave(client, 0)
    assert [(c, b.timestamp_start) for c, b in client.poll_clocked_waveforms()] == [(1, 0)]
    assert client.rx_stats()["gap_samples"] == 0
