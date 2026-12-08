"""Real-time spike detection and two-stage online spike sorting."""

from .online_sorter import (
    ChannelOnlineSorter,
    compute_isi_violation_rate,
    detect_spikes_in_block,
)

__all__ = [
    "ChannelOnlineSorter",
    "compute_isi_violation_rate",
    "detect_spikes_in_block",
]
