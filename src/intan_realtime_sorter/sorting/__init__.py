"""实时 Spike 检波、可插拔 BaseSpikeSorter 契约与算法注册表。"""

from .base import BaseSpikeSorter
from .catalog import (
    ALGORITHM_CATALOG,
    MODE_CATALOG,
    algorithm_label,
    describe_plugin,
    plugin_name_for,
)
from .clustering import select_cluster_labels
from .hybrid_template_sorter import HybridTemplateMatchSorter, is_spikeinterface_available
from .online_models import (
    OnlineBayesSorter,
    OnlineBayesSpatialSorter,
    OnlineGMMSorter,
    OnlineGMMSpatialSorter,
    OnlineKMeansSorter,
    OnlineKMeansSpatialSorter,
)
from .online_sorter import (
    ChannelOnlineSorter,
    PCABayesOnlineSorter,
    PCAGMMOnlineSorter,
    PCAKMeansOnlineSorter,
    compute_isi_violation_rate,
    detect_spikes_in_block,
    estimate_detection_threshold_uv,
    estimate_noise_std_uv,
)
from .registry import create_sorter, get_sorter_class, list_sorters, register_sorter
from .spatial_sorter import (
    PCABayesSpatialSorter,
    PCAKMeansSpatialSorter,
    SpatialMultiChannelSorter,
)

__all__ = [
    "ALGORITHM_CATALOG",
    "BaseSpikeSorter",
    "ChannelOnlineSorter",
    "HybridTemplateMatchSorter",
    "MODE_CATALOG",
    "OnlineBayesSorter",
    "OnlineBayesSpatialSorter",
    "OnlineGMMSorter",
    "OnlineGMMSpatialSorter",
    "OnlineKMeansSorter",
    "OnlineKMeansSpatialSorter",
    "PCABayesOnlineSorter",
    "PCABayesSpatialSorter",
    "PCAGMMOnlineSorter",
    "PCAKMeansOnlineSorter",
    "PCAKMeansSpatialSorter",
    "SpatialMultiChannelSorter",
    "algorithm_label",
    "compute_isi_violation_rate",
    "create_sorter",
    "describe_plugin",
    "detect_spikes_in_block",
    "estimate_detection_threshold_uv",
    "estimate_noise_std_uv",
    "get_sorter_class",
    "is_spikeinterface_available",
    "list_sorters",
    "plugin_name_for",
    "register_sorter",
    "select_cluster_labels",
]
