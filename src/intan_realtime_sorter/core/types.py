"""Frozen data contracts defining the boundary between IO, sorting, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class ChannelConfig:
    """Configuration for a single amplifier recording channel."""

    channel_index: int
    native_name: str
    port: str
    threshold_uv: float = -50.0
    enabled: bool = True


@dataclass(slots=True)
class AcquisitionMetadata:
    """Hardware/source metadata obtained when connecting to a data source."""

    sample_rate_hz: float
    num_channels: int
    channels: list[ChannelConfig] = field(default_factory=list)
    source_name: str = "unknown"


@dataclass(slots=True)
class WaveformBlock:
    """A contiguous multi-channel block of high-pass filtered neural samples in microvolts."""

    timestamp_start: int
    sample_rate_hz: float
    channel_indices: np.ndarray  # shape: (C,), dtype: int32
    samples_uv: np.ndarray  # shape: (C, T), dtype: float32

    def validate(self) -> None:
        """Validate array dimensions, dtypes, and channel-count consistency."""
        if self.channel_indices.ndim != 1:
            raise ValueError(f"channel_indices must be 1D, got shape {self.channel_indices.shape}")
        if self.channel_indices.dtype != np.int32:
            raise ValueError(f"channel_indices must be int32, got {self.channel_indices.dtype}")
        if self.samples_uv.ndim != 2:
            raise ValueError(f"samples_uv must be 2D, got shape {self.samples_uv.shape}")
        if self.samples_uv.dtype != np.float32:
            raise ValueError(f"samples_uv must be float32, got {self.samples_uv.dtype}")
        if self.samples_uv.shape[0] != self.channel_indices.shape[0]:
            n_uv = self.samples_uv.shape[0]
            n_ch = self.channel_indices.shape[0]
            raise ValueError(
                f"samples_uv channel dimension {n_uv} != len(channel_indices) {n_ch}"
            )


@dataclass(slots=True)
class SpikeEvent:
    """Lightweight threshold-crossing event across all channels (used for 1024ch overview)."""

    timestamp: int
    channel_index: int
    spike_id: int = 1


@dataclass(slots=True)
class SpikeSnippet:
    """Extracted single-channel spike waveform snippet in microvolts."""

    timestamp: int
    channel_index: int
    waveform_uv: np.ndarray  # shape: (W,), dtype: float32
    unit_id: int = 0  # 0 means unsorted / noise

    def validate(self) -> None:
        """Validate snippet waveform shape and dtype."""
        if self.waveform_uv.ndim != 1:
            raise ValueError(f"waveform_uv must be 1D, got shape {self.waveform_uv.shape}")
        if self.waveform_uv.dtype != np.float32:
            raise ValueError(f"waveform_uv must be float32, got {self.waveform_uv.dtype}")


@dataclass(slots=True)
class UnitTemplate:
    """Calibrated single-unit template and rejection boundary for real-time matching."""

    channel_index: int
    unit_id: int
    mean_waveform_uv: np.ndarray
    pca_center: np.ndarray
    max_distance: float
    firing_rate_hz: float = 0.0
