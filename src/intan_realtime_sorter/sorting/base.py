"""可插拔在线 Spike 分选算法统一抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock


class BaseSpikeSorter(ABC):
    """所有单通道、多通道及混合分选算法插件必须实现的块级标准接口。"""

    name: ClassVar[str] = ""
    display_name: ClassVar[str] = ""
    supports_multichannel: ClassVar[bool] = False

    @property
    @abstractmethod
    def is_calibrated(self) -> bool:
        """若分选器已完成校准并具备可用模板，则返回 True。"""

    @abstractmethod
    def configure(
        self,
        sample_rate_hz: float,
        thresholds_uv: dict[int, float] | float = -50.0,
        probe_geometry: ProbeGeometry | None = None,
    ) -> None:
        """初始化采样率、各通道检波阈值及可选的探针空间坐标。"""

    @abstractmethod
    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        """动态更新指定通道的 Spike 检波阈值（单位：µV）。"""

    @abstractmethod
    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        """利用一段校准波形块构建神经元模板（支持在线聚类或外部校准引擎）。"""

    @abstractmethod
    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        """处理单个 WaveformBlock，返回检出（或已分选打标）的 SpikeSnippet 列表。"""

    @abstractmethod
    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        """返回全部或指定通道当前已锁定的 UnitTemplate 列表。"""

    @abstractmethod
    def reset(self) -> None:
        """清除已校准的模板状态，恢复到未校准状态。"""
