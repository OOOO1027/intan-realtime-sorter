"""A-06. Two asynchronous RHX streams share one unwrapped sample clock."""

import struct

import numpy as np
import pytest

from intan_realtime_sorter.io.rhx_client import RHXClient, waveform_block_dtype
from intan_realtime_sorter.ui.state import UIStateStore

_WRAP = 1 << 32


def _client() -> RHXClient:
    client = RHXClient()
    client._sample_rate_hz = 30000
    client._num_channels = 1
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}}
    client._raw_name_to_index = {b"A-000": 0}
    client._rebuild_layout()
    return client


def _wave(client: RHXClient, start: int, blocks: int = 1) -> None:
    data = np.zeros(blocks, dtype=waveform_block_dtype(1))
    data["magic"] = 0x2EF07A08
    data["frames"]["timestamp"] = (start + np.arange(128 * blocks)).reshape(blocks, 128)
    data["frames"]["words"] = 32768
    client._consume_waveform(bytearray(data.tobytes()))


def _spikes(client: RHXClient, *ticks: int) -> None:
    data = b"".join(struct.pack("<I5sIB", 0x3AE2710F, b"A-000", t, 1) for t in ticks)
    client._consume_spikes(bytearray(data))


def test_spikes_rewind_before_waveforms_cannot_enter_open_epoch() -> None:
    """A reset inside one 5002 read must also protect subsequent reads until 5001 resets."""
    client = _client()
    state = UIStateStore(1)
    _wave(client, 0, 8)
    _spikes(client, 900, 50)
    _spikes(client, 960)
    state.commit_batch(client.poll_waveform_blocks(), [], client.poll_clocked_events(), None, {})
    report = state.statistics_copy()
    assert [s.timestamp_sample for s in report.epochs[0].events] == [900]
    assert [(s.clock_id, s.timestamp_sample) for s in report.pending] == [(None, 50), (None, 960)]
    _wave(client, 0)
    _spikes(client, 1000, 1024)
    assert [clock for clock, _ in client.poll_clocked_events()] == [None, 1]


def test_spike_high_water_mark_extends_past_last_waveform() -> None:
    """Events can lead voltage on both sides of a reset."""
    client = _client()
    _wave(client, 0)
    _spikes(client, 900)
    _spikes(client, 20, 850)
    _wave(client, 0)
    _spikes(client, 900, 901)
    assert [c for c, _ in client.poll_clocked_events()] == [0, None, None, None, 1]


@pytest.mark.parametrize("offset", [128, 64])
def test_wrap_preserves_waveform_and_event_positions(offset: int) -> None:
    """Wrap between blocks or inside a block, with spikes leading the next read."""
    client = _client()
    _wave(client, _WRAP - offset)
    _spikes(client, _WRAP - 20, 70)
    _wave(client, 128 - offset)
    _spikes(client, 120)
    blocks = client.poll_clocked_waveforms()
    assert [(c, b.timestamp_start) for c, b in blocks] == [
        (0, _WRAP - offset), (0, _WRAP + 128 - offset)
    ]
    assert [(c, e.timestamp) for c, e in client.poll_clocked_events()] == [
        (0, _WRAP - 20), (0, _WRAP + 70), (0, _WRAP + 120)
    ]
    assert client.rx_stats()["gap_samples"] == 0


def test_wrap_with_a_gap_keeps_lagging_spikes_in_the_same_clock() -> None:
    """A real 12-point gap can straddle zero, with both events arriving afterwards."""
    client = _client()
    _wave(client, _WRAP - 133)
    _wave(client, 7)
    _spikes(client, _WRAP - 8, 30)
    assert [(c, b.timestamp_start) for c, b in client.poll_clocked_waveforms()] == [
        (0, _WRAP - 133), (0, _WRAP + 7)
    ]
    assert client.rx_stats()["gap_intervals"] == [(_WRAP - 5, _WRAP + 7)]
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
        (0, _WRAP - 8), (0, _WRAP + 30)
    ]


def test_large_rewind_is_not_a_billion_sample_forward_gap() -> None:
    """Reset from beyond the signed midpoint before reaching the counter boundary."""
    client = _client()
    _wave(client, 0x90000000)
    _spikes(client, 0x90000010, 50)
    _wave(client, 0)
    _wave(client, 128)
    assert [(c, b.timestamp_start) for c, b in client.poll_clocked_waveforms()] == [
        (0, 0x90000000), (1, 0), (1, 128)
    ]
    assert client.rx_stats()["gap_samples"] == 0
    assert client.rx_stats()["gap_intervals"] == []
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
        (0, 0x90000010), (None, 50)
    ]


def test_spikes_can_cross_zero_before_the_first_waveform() -> None:
    """Use the event clock while the voltage port is still waiting for its first block."""
    client = _client()
    _spikes(client, _WRAP - 12)
    _spikes(client, 4)
    _wave(client, 0)
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
        (0, _WRAP - 12), (0, _WRAP + 4)
    ]
    assert [(c, b.timestamp_start) for c, b in client.poll_clocked_waveforms()] == [(0, _WRAP)]


def test_negative_signed_delta_can_have_a_larger_raw_tick() -> None:
    """A short step backwards over zero must not be treated as a forward jump."""
    client = _client()
    _wave(client, 0)
    _wave(client, _WRAP - 128)
    assert [(c, b.timestamp_start) for c, b in client.poll_clocked_waveforms()] == [
        (0, 0), (1, _WRAP - 128)
    ]
    assert client.rx_stats()["gap_samples"] == 0


def test_real_rewind_after_wrap_does_not_block_an_entire_counter_cycle() -> None:
    """Only repeated ticks from the latest lap overlap after a subsequent reset."""
    client = _client()
    _wave(client, _WRAP - 128, 3)
    _spikes(client, 210)
    _wave(client, 0, 3)
    _spikes(client, 50, 255, 256)
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
        (0, _WRAP + 210), (None, 50), (None, 255), (1, 256)
    ]
    assert client.rx_stats()["gap_samples"] == 0


def test_nearby_event_reordering_does_not_mask_a_later_rewind() -> None:
    """Tolerate local reordering without lowering the independent high water mark."""
    client = _client()
    _wave(client, 0, 4)
    _spikes(client, 500, 450, 500, 490, 372)
    assert [c for c, _ in client.poll_clocked_events()] == [0, 0, 0, 0, None]


def test_unanchored_pre_wrap_event_does_not_poison_first_live_block() -> None:
    """An event predating the observed counter origin cannot mark live ticks ambiguous."""
    client = _client()
    _wave(client, 0)
    _spikes(client, _WRAP - 200, 40)
    assert [(c, s.timestamp) for c, s in client.poll_clocked_events()] == [
        (None, _WRAP - 200), (0, 40)
    ]
