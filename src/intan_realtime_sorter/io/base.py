"""Abstract acquisition source interface implemented by MockDataSource and RHXClient."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..core.types import AcquisitionMetadata, SpikeEvent, WaveformBlock


class BaseDataSource(ABC):
    """Contract between acquisition backends (Intan RHX / Mock) and downstream processing."""

    @abstractmethod
    def connect(self) -> AcquisitionMetadata:
        """Connect to the data source and return hardware/stream metadata."""

    @abstractmethod
    def disconnect(self) -> None:
        """Stop any background threads and close all connections cleanly."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the data source is currently connected."""

    @abstractmethod
    def start_acquisition(self) -> None:
        """Start streaming continuous subset waveforms and global spike events."""

    @abstractmethod
    def stop_acquisition(self) -> None:
        """Stop streaming without dropping metadata or connection state if supported."""

    @abstractmethod
    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        """Switch which subset of channels streams full high-pass waveforms."""

    @abstractmethod
    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        """Update the spike detection threshold (in µV) for a channel."""

    @abstractmethod
    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        """Non-blocking read of buffered WaveformBlock items."""

    @abstractmethod
    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        """Non-blocking read of buffered lightweight SpikeEvent items."""

    @abstractmethod
    def get_dropped_count(self) -> int:
        """Total count of items evicted by bounded ring buffers due to slow consumption."""
