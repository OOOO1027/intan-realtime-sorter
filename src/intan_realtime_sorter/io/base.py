"""采集数据源抽象基类：由 MockDataSource 与 RHXClient 共同实现。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..core.types import AcquisitionMetadata, SpikeEvent, WaveformBlock


class BaseDataSource(ABC):
    """采集后端（Intan RHX / 模拟源）与下游分选、界面模块之间的统一契约。"""

    @abstractmethod
    def connect(self) -> AcquisitionMetadata:
        """连接到数据源并返回硬件及采样流元数据。"""

    @abstractmethod
    def disconnect(self) -> None:
        """停止后台接收线程并干净地关闭所有连接。"""

    @abstractmethod
    def is_connected(self) -> bool:
        """若当前处于已连接状态则返回 True。"""

    @abstractmethod
    def start_acquisition(self) -> None:
        """开始推流选中子集的连续波形与全通道轻量 Spike 事件。"""

    @abstractmethod
    def stop_acquisition(self) -> None:
        """停止推流（尽量保留连接和元数据状态）。"""

    @abstractmethod
    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        """动态切换需要传输高通连续波形的通道子集。"""

    @abstractmethod
    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        """更新指定通道的 Spike 检测阈值（单位：µV）。"""

    @abstractmethod
    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        """非阻塞读取缓冲区中的 WaveformBlock 列表。"""

    @abstractmethod
    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        """非阻塞读取缓冲区中的轻量 SpikeEvent 列表。"""

    @abstractmethod
    def get_dropped_count(self) -> int:
        """返回因下游消费过慢而被环形缓冲覆盖丢弃的累计条目数。"""
