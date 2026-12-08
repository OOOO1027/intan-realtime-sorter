"""冻结的数据契约：严格定义采集层（IO）、分选层（Sorting）与界面层（UI）的边界。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class ChannelConfig:
    """单个放大器采集通道的配置信息。"""

    channel_index: int
    native_name: str
    port: str
    threshold_uv: float = -50.0
    enabled: bool = True


@dataclass(slots=True)
class AcquisitionMetadata:
    """连接数据源时获取的硬件与流元数据。"""

    sample_rate_hz: float
    num_channels: int
    channels: list[ChannelConfig] = field(default_factory=list)
    source_name: str = "unknown"


@dataclass(slots=True)
class WaveformBlock:
    """一段连续的多通道高通滤波神经波形数据块（单位：µV）。"""

    timestamp_start: int
    sample_rate_hz: float
    channel_indices: np.ndarray  # 形状: (C,), dtype: int32
    samples_uv: np.ndarray  # 形状: (C, T), dtype: float32

    def validate(self) -> None:
        """校验数组维度、数据类型及通道数一致性。"""
        if self.channel_indices.ndim != 1:
            shape = self.channel_indices.shape
            raise ValueError(f"channel_indices 必须为 1D 数组，实际形状为 {shape}")
        if self.channel_indices.dtype != np.int32:
            raise ValueError(f"channel_indices 必须为 int32，实际为 {self.channel_indices.dtype}")
        if self.samples_uv.ndim != 2:
            raise ValueError(f"samples_uv 必须为 2D 数组，实际形状为 {self.samples_uv.shape}")
        if self.samples_uv.dtype != np.float32:
            raise ValueError(f"samples_uv 必须为 float32，实际为 {self.samples_uv.dtype}")
        if self.samples_uv.shape[0] != self.channel_indices.shape[0]:
            n_uv = self.samples_uv.shape[0]
            n_ch = self.channel_indices.shape[0]
            raise ValueError(
                f"samples_uv 通道维 ({n_uv}) 与 channel_indices 长度 ({n_ch}) 不一致"
            )


@dataclass(slots=True)
class SpikeEvent:
    """覆盖全通道的轻量阈值触发事件（用于驱动 1024 通道全局活跃度总览）。"""

    timestamp: int
    channel_index: int
    spike_id: int = 1


@dataclass(slots=True)
class SpikeSnippet:
    """从单通道波形中截取并对齐的 Spike 片段（单位：µV）。"""

    timestamp: int
    channel_index: int
    waveform_uv: np.ndarray  # 形状: (W,), dtype: float32
    unit_id: int = 0  # 0 表示未分选或离群噪声

    def validate(self) -> None:
        """校验波形片段的维度与数据类型。"""
        if self.waveform_uv.ndim != 1:
            raise ValueError(f"waveform_uv 必须为 1D 数组，实际形状为 {self.waveform_uv.shape}")
        if self.waveform_uv.dtype != np.float32:
            raise ValueError(f"waveform_uv 必须为 float32，实际为 {self.waveform_uv.dtype}")


@dataclass(slots=True)
class UnitTemplate:
    """校准阶段生成的单神经元模板及实时匹配拒识边界。"""

    channel_index: int
    unit_id: int
    mean_waveform_uv: np.ndarray
    pca_center: np.ndarray
    max_distance: float
    firing_rate_hz: float = 0.0
