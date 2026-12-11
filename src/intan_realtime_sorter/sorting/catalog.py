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

MODE_CATALOG: tuple[tuple[str, str], ...] = (
    ("single", "单通道独立"),
    ("multichannel", "四通道联合"),
)

_DEFAULT_ALGORITHM = ALGORITHM_CATALOG[0]["key"]
_DEFAULT_MODE = MODE_CATALOG[0][0]


def algorithm_label(key: str) -> str:
    for item in ALGORITHM_CATALOG:
        if item["key"] == key:
            return str(item["label"])
    raise KeyError(f"未知分选算法：{key!r}")


def algorithm_description(key: str) -> str:
    for item in ALGORITHM_CATALOG:
        if item["key"] == key:
            return str(item["description"])
    raise KeyError(f"未知分选算法：{key!r}")


def algorithm_requires_calibration(key: str) -> bool:
    for item in ALGORITHM_CATALOG:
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
    for item in ALGORITHM_CATALOG:
        if item["key"] == algorithm_key:
            return str(item[mode])
    raise KeyError(f"未知分选算法：{algorithm_key!r}")


def describe_plugin(name: str) -> tuple[str, str]:
    """把插件名还原为 (算法 key, 模式)；未知插件回退到默认组合。"""
    for item in ALGORITHM_CATALOG:
        for mode, _label in MODE_CATALOG:
            if item[mode] == name:
                return item["key"], mode
    return _DEFAULT_ALGORITHM, _DEFAULT_MODE


def default_algorithm() -> str:
    return _DEFAULT_ALGORITHM


def default_mode() -> str:
    return _DEFAULT_MODE
