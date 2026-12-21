"""算法目录：把“聚类算法”与“单通道 / 多通道模式”两个维度组合成注册表插件名。

UI 只展示算法与模式两个下拉框，插件名由本模块统一映射，避免把模式写进算法名称。
"""

from __future__ import annotations

ALGORITHM_CATALOG: tuple[dict[str, object], ...] = (
    {
        "key": "pca_gmm",
        "label": "PCA + GMM",
        "single": "online_gmm",
        "multichannel": "online_gmm_multichannel",
        "requires_calibration": False,
        "description": "PCA 特征空间 + 在线滚动 GMM（无需校准）",
    },
    {
        "key": "pca_kmeans",
        "label": "PCA + K-means",
        "single": "online_kmeans",
        "multichannel": "online_kmeans_multichannel",
        "requires_calibration": False,
        "description": "PCA 特征空间 + 在线滚动 K-means（无需校准）",
    },
    {
        "key": "pca_bayes",
        "label": "PCA + Bayesian EM",
        "single": "online_bayes",
        "multichannel": "online_bayes_multichannel",
        "requires_calibration": False,
        "description": "PCA 特征空间 + 在线滚动贝叶斯 GMM（无需校准）",
    },
    {
        "key": "template",
        "label": "模板匹配（校准）",
        "single": "pca_gmm_online",
        "multichannel": "spatial_pca_gmm",
        "requires_calibration": True,
        "description": "校准建均值波形模板 + 在线距离匹配",
    },
)

# 保持默认菜单不变，显式指定的校准算法和仅供程序调用的单道插件也要能反查。
_ALL_ALGORITHMS = ALGORITHM_CATALOG + (
    {
        "key": "calibrated_kmeans",
        "label": "PCA + K-means（校准）",
        "single": "pca_kmeans",
        "multichannel": "pca_kmeans_multichannel",
        "requires_calibration": True,
    },
    {
        "key": "calibrated_bayes",
        "label": "PCA + Bayesian EM（校准）",
        "single": "pca_bayes",
        "multichannel": "pca_bayes_multichannel",
        "requires_calibration": True,
    },
    {
        "key": "spikeinterface_hybrid",
        "label": "SpikeInterface 混合模板",
        "single": "spikeinterface_hybrid",
        "requires_calibration": True,
    },
    {
        "key": "threshold_only",
        "label": "仅阈值检波",
        "single": "threshold_only",
        "requires_calibration": False,
    },
)

MODE_CATALOG: tuple[tuple[str, str], ...] = (
    ("single", "单通道独立"),
    ("multichannel", "四通道联合"),
)

_DEFAULT_ALGORITHM = ALGORITHM_CATALOG[0]["key"]
_DEFAULT_MODE = MODE_CATALOG[0][0]


def algorithm_label(key: str) -> str:
    for item in _ALL_ALGORITHMS:
        if item["key"] == key:
            return str(item["label"])
    raise KeyError(f"未知分选算法：{key!r}")


def algorithm_description(key: str) -> str:
    for item in _ALL_ALGORITHMS:
        if item["key"] == key:
            return str(item.get("description", item["label"]))
    raise KeyError(f"未知分选算法：{key!r}")


def algorithm_requires_calibration(key: str) -> bool:
    for item in _ALL_ALGORITHMS:
        if item["key"] == key:
            return bool(item["requires_calibration"])
    raise KeyError(f"未知分选算法：{key!r}")


def mode_label(mode: str) -> str:
    for key, label in MODE_CATALOG:
        if key == mode:
            return label
    raise KeyError(f"未知分选模式：{mode!r}")


def plugin_name_for(algorithm_key: str, mode: str) -> str:
    """把 (算法, 模式) 映射为注册表中的插件名。"""
    if mode not in dict(MODE_CATALOG):
        raise KeyError(f"未知分选模式：{mode!r}")
    for item in _ALL_ALGORITHMS:
        if item["key"] == algorithm_key:
            if mode not in item:
                raise KeyError(f"算法 {algorithm_key!r} 不支持模式 {mode!r}")
            return str(item[mode])
    raise KeyError(f"未知分选算法：{algorithm_key!r}")


def describe_plugin(name: str) -> tuple[str, str]:
    """把插件名还原为 (算法 key, 模式)，未知插件明确报错。"""
    for item in _ALL_ALGORITHMS:
        for mode, _label in MODE_CATALOG:
            if item.get(mode) == name:
                return str(item["key"]), mode
    raise KeyError(f"未知分选插件：{name!r}")


def default_algorithm() -> str:
    return _DEFAULT_ALGORITHM


def default_mode() -> str:
    return _DEFAULT_MODE
