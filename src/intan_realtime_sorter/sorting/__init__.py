"""实时 Spike 检波、可插拔 BaseSpikeSorter 契约与算法注册表。"""

from .base import BaseSpikeSorter
from .online_sorter import (
    ChannelOnlineSorter,
    PCAGMMOnlineSorter,
    ThresholdOnlySorter,
    compute_isi_violation_rate,
    detect_spikes_in_block,
)
from .registry import create_sorter, get_sorter_class, list_sorters, register_sorter

__all__ = [
    "BaseSpikeSorter",
    "ChannelOnlineSorter",
    "PCAGMMOnlineSorter",
    "ThresholdOnlySorter",
    "compute_isi_violation_rate",
    "create_sorter",
    "detect_spikes_in_block",
    "get_sorter_class",
    "list_sorters",
    "register_sorter",
]
