"""Intan RHX live TCP client skeleton implementing BaseDataSource.

Primary owner: @hllwlc
Reference: Intan RHX TCP Control documentation & official Python TCP examples.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.ring_buffer import BoundedRingBuffer
from ..core.types import AcquisitionMetadata, SpikeEvent, WaveformBlock
from .base import BaseDataSource


@dataclass(slots=True)
class RHXConnectionConfig:
    """Network and scaling configuration for connecting to an Intan RHX server."""

    host: str = "127.0.0.1"
    command_port: int = 5000
    waveform_port: int = 5001
    spike_port: int = 5002
    block_size: int = 128
    adc_to_uv_scale: float = 0.195
    adc_zero_offset: int = 32768
    socket_timeout_s: float = 2.0
    waveform_buffer_capacity: int = 512
    spike_buffer_capacity: int = 16384


def format_enable_high_command(native_name: str, enabled: bool) -> str:
    """Format an RHX TCP command toggling HIGH-band waveform output for a channel."""
    flag = "true" if enabled else "false"
    return f"set {native_name}.tcpdataoutputenabledhigh {flag}"


def format_enable_spike_command(native_name: str, enabled: bool) -> str:
    """Format an RHX TCP command toggling spike event output for a channel."""
    flag = "true" if enabled else "false"
    return f"set {native_name}.tcpdataoutputenabledspike {flag}"


def adc_counts_to_uv(
    raw_counts: np.ndarray,
    adc_zero_offset: int = 32768,
    adc_to_uv_scale: float = 0.195,
) -> np.ndarray:
    """Convert raw uint16 ADC counts from Intan RHX TCP stream into float32 microvolts."""
    centered = raw_counts.astype(np.float32) - np.float32(adc_zero_offset)
    return (centered * np.float32(adc_to_uv_scale)).astype(np.float32)


class RHXClient(BaseDataSource):
    """Live TCP client for Intan RHX (ports 5000 Command, 5001 Waveform, 5002 Spike).

    Implementation checklist for @hllwlc:
    1. In ``connect()``, open TCP sockets to ``command_port``, ``waveform_port``, and
       ``spike_port``, query sample rate & available native channel names over ``5000``,
       and populate ``AcquisitionMetadata``.
    2. In ``start_acquisition()``, enable ``tcpdataoutputenabledspike`` across channels and
       ``tcpdataoutputenabledhigh`` for the active subset, start dedicated receiver threads
       that ONLY unpack via ``numpy.frombuffer`` and push into ``_waveform_buffer`` /
       ``_spike_buffer``, and optionally issue ``set runmode run``.
    3. In ``set_active_waveform_channels()``, disable old active channels and enable new
       channels on port ``5000`` without interrupting acquisition.
    """

    def __init__(self, config: RHXConnectionConfig | None = None) -> None:
        self.config = config or RHXConnectionConfig()
        self._waveform_buffer: BoundedRingBuffer[WaveformBlock] = BoundedRingBuffer(
            self.config.waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[SpikeEvent] = BoundedRingBuffer(
            self.config.spike_buffer_capacity
        )
        self._connected = False
        self._metadata: AcquisitionMetadata | None = None

    def connect(self) -> AcquisitionMetadata:
        raise NotImplementedError(
            "RHXClient.connect() is not implemented yet. Tracked in Issue #3."
        )

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def start_acquisition(self) -> None:
        raise NotImplementedError(
            "RHXClient.start_acquisition() is not implemented yet. Tracked in Issue #3."
        )

    def stop_acquisition(self) -> None:
        raise NotImplementedError(
            "RHXClient.stop_acquisition() is not implemented yet. Tracked in Issue #3."
        )

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        raise NotImplementedError(
            "RHXClient.set_active_waveform_channels() is not implemented yet. Tracked in Issue #3."
        )

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        raise NotImplementedError(
            "RHXClient.set_channel_threshold() is not implemented yet. Tracked in Issue #3."
        )

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        return self._waveform_buffer.pop_all(max_blocks)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        return self._spike_buffer.pop_all(max_events)

    def get_dropped_count(self) -> int:
        return self._waveform_buffer.dropped_count + self._spike_buffer.dropped_count
