"""Distinguish unknown 5002 names, event overruns and lost waveform blocks."""

import json
import struct
from pathlib import Path

from devtools.demo_source import SyntheticDemoSource
from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.core.types import SpikeEvent
from intan_realtime_sorter.io.rhx_client import RHXClient
from intan_realtime_sorter.ui.state import UIStateStore


def test_i4_unknown_events_counted_once_per_packet_and_exported(tmp_path: Path) -> None:
    """Repeated names count every time, while a repeated poll adds no new losses."""
    client = RHXClient()
    client._raw_name_to_index = {b"A-000": 0}
    state = UIStateStore(1)
    for t, name in enumerate([b"A-001", b"A-001", b"A-000", b"B-123"]):
        client._consume_spikes(bytearray(struct.pack("<I5sIB", 0x3AE2710F, name, t, 1)))
        state.commit_batch([], [], [], None, client.rx_stats())
    stats = client.rx_stats()
    state.commit_batch([], [], [], None, stats)
    assert [e.timestamp for e in client.poll_spike_events()] == [2]
    assert stats["spike_dropped_events"] == 0
    assert stats.get("spike_unknown_events") == 3
    state.new_epoch("stop")
    export_session_bundle(tmp_path, state.statistics_copy())
    epoch = json.loads((tmp_path / "manifest.json").read_text())["epochs"][0]
    assert epoch["losses"]["spike_unknown_events"] == 3
    client._reset_diagnostics()
    assert client.rx_stats()["spike_unknown_events"] == 0


def test_i5_event_overflow_is_not_a_lost_voltage_block() -> None:
    """A bounded event queue has no bearing on the demo waveform counter."""
    source = SyntheticDemoSource(1, "pure_noise")
    source.connect()
    source._events = BoundedRingBuffer(2)
    for i in range(5):
        source._events.push(SpikeEvent(i, 0))
    assert source.rx_stats()["spike_dropped_events"] == 3
    assert source.get_dropped_count() == 0
