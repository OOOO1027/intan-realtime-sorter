"""Contract tests for core types, ring buffer, MockDataSource, and RHXClient helpers."""

from __future__ import annotations

import time

import numpy as np
import pytest

from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.io.base import BaseDataSource
from intan_realtime_sorter.io.mock_source import MockDataSource
from intan_realtime_sorter.io.rhx_client import (
    RHXClient,
    adc_counts_to_uv,
    format_enable_high_command,
    format_enable_spike_command,
)


def test_ring_buffer_eviction_and_fifo_order() -> None:
    buf: BoundedRingBuffer[int] = BoundedRingBuffer(capacity=3)
    assert buf.push(1) is True
    assert buf.push(2) is True
    assert buf.push(3) is True
    assert buf.push(4) is False  # evicts 1
    assert buf.dropped_count == 1
    assert buf.total_pushed == 4
    assert buf.pop_all() == [2, 3, 4]
    assert buf.size == 0


def test_waveform_block_and_snippet_validation() -> None:
    valid_block = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0, 1], dtype=np.int32),
        samples_uv=np.zeros((2, 128), dtype=np.float32),
    )
    valid_block.validate()

    bad_dtype_block = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0, 1], dtype=np.int64),
        samples_uv=np.zeros((2, 128), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        bad_dtype_block.validate()

    bad_shape_block = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0, 1], dtype=np.int32),
        samples_uv=np.zeros((3, 128), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        bad_shape_block.validate()

    bad_snippet = SpikeSnippet(
        timestamp=10,
        channel_index=0,
        waveform_uv=np.zeros((2, 30), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        bad_snippet.validate()


def test_rhx_client_helpers_and_interface() -> None:
    client = RHXClient()
    assert isinstance(client, BaseDataSource)
    assert client.is_connected() is False
    assert client.get_dropped_count() == 0
    assert format_enable_high_command("A-005", True) == "set A-005.tcpdataoutputenabledhigh true"
    spike_cmd = format_enable_spike_command("B-012", False)
    assert spike_cmd == "set B-012.tcpdataoutputenabledspike false"

    counts = np.array([32768, 33768, 31768], dtype=np.uint16)
    uv = adc_counts_to_uv(counts)
    assert uv.dtype == np.float32
    np.testing.assert_allclose(uv, np.array([0.0, 195.0, -195.0], dtype=np.float32), atol=1e-4)


def test_mock_source_contract_and_channel_switching() -> None:
    source = MockDataSource(
        num_channels=1024,
        active_channels=[0, 1, 2, 3],
        realtime=False,
        spike_prob_per_block=0.4,
    )
    assert isinstance(source, BaseDataSource)
    meta = source.connect()
    assert meta.num_channels == 1024
    assert meta.sample_rate_hz == 30000.0
    assert source.is_connected() is True

    source.start_acquisition()
    try:
        time.sleep(0.06)
        blocks = source.poll_waveform_blocks(max_blocks=16)
        events = source.poll_spike_events(max_events=1024)
        assert len(blocks) > 0
        assert len(events) > 0
        for blk in blocks:
            blk.validate()
            assert list(blk.channel_indices) == [0, 1, 2, 3]

        # Switch active subset dynamically
        source.set_active_waveform_channels([32, 33, 34, 35])
        # Drain stale blocks buffered before the switch
        time.sleep(0.03)
        source.poll_waveform_blocks(max_blocks=256)
        time.sleep(0.05)
        new_blocks = source.poll_waveform_blocks(max_blocks=16)
        assert len(new_blocks) > 0
        assert list(new_blocks[-1].channel_indices) == [32, 33, 34, 35]
    finally:
        source.disconnect()
        assert source.is_connected() is False
