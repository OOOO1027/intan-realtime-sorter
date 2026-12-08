"""实时 Spike 检波、可插拔 BaseSpikeSorter 契约与算法注册表。"""

from .base import BaseSpikeSorter
from .hybrid_template_sorter import HybridTemplateMatchSorter, is_spikeinterface_available
from .online_sorter import (
    ChannelOnlineSorter,
    PCAGMMOnlineSorter,
    ThresholdOnlySorter,
    compute_isi_violation_rate,
    detect_spikes_in_block,
    estimate_detection_threshold_uv,
    estimate_noise_std_uv,
)
from .registry import create_sorter, get_sorter_class, list_sorters, register_sorter
from .spatial_sorter import SpatialMultiChannelSorter

__all__ = [
    "BaseSpikeSorter",
    "ChannelOnlineSorter",
    "HybridTemplateMatchSorter",
    "PCAGMMOnlineSorter",
    "SpatialMultiChannelSorter",
    "ThresholdOnlySorter",
    "compute_isi_violation_rate",
    "create_sorter",
    "detect_spikes_in_block",
    "estimate_detection_threshold_uv",
    "estimate_noise_std_uv",
    "get_sorter_class",
    "is_spikeinterface_available",
    "list_sorters",
    "register_sorter",
]
