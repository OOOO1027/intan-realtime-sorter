"""在线分选算法插件注册表：支持按名称热插拔与 UI 动态发现。"""

from __future__ import annotations

from typing import Any

from .base import BaseSpikeSorter

_SORTER_REGISTRY: dict[str, type[BaseSpikeSorter]] = {}


def register_sorter(cls: type[BaseSpikeSorter]) -> type[BaseSpikeSorter]:
    """类装饰器：将 BaseSpikeSorter 子类注册到全局算法列表。"""
    sorter_name = getattr(cls, "name", "").strip()
    if not sorter_name:
        raise ValueError(f"分选器类 {cls.__name__} 必须定义非空类属性 `name`")
    if not issubclass(cls, BaseSpikeSorter):
        raise TypeError(f"{cls.__name__} 必须继承自 BaseSpikeSorter")
    _SORTER_REGISTRY[sorter_name] = cls
    return cls


def get_sorter_class(name: str) -> type[BaseSpikeSorter]:
    """按注册名获取分选器类；若不存在则给出清晰的可用列表提示。"""
    if name not in _SORTER_REGISTRY:
        available = ", ".join(sorted(_SORTER_REGISTRY.keys())) or "<无>"
        raise KeyError(f"未找到分选算法 {name!r}，当前已注册算法：{available}")
    return _SORTER_REGISTRY[name]


def create_sorter(name: str, **kwargs: Any) -> BaseSpikeSorter:
    """按注册名实例化一个 BaseSpikeSorter 插件对象。"""
    if name == "threshold_only":
        # 仅用于离线对照测试的隐藏 baseline，不进入 UI/算法目录。
        from .online_sorter import ThresholdOnlySorter

        return ThresholdOnlySorter(**kwargs)
    cls = get_sorter_class(name)
    return cls(**kwargs)


def list_sorters(include_hidden: bool = False) -> list[dict[str, Any]]:
    """列出全部已注册分选器的元信息（供 CLI 与 UI 下拉菜单展示）。

    标记了 ``hidden = True`` 的插件（如预留的 SpikeInterface 混合入口）默认不展示，
    但仍可通过 ``create_sorter`` 显式实例化，便于后续接线与回归测试。
    """
    items: list[dict[str, Any]] = []
    for name, cls in sorted(_SORTER_REGISTRY.items()):
        hidden = bool(getattr(cls, "hidden", False))
        if hidden and not include_hidden:
            continue
        items.append(
            {
                "name": name,
                "display_name": getattr(cls, "display_name", "") or name,
                "supports_multichannel": bool(getattr(cls, "supports_multichannel", False)),
                "hidden": hidden,
            }
        )
    return items
