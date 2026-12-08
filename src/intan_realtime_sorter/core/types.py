"""冻结的数据契约：严格定义采集层（IO）、分选层（Sorting）与界面层（UI）的边界。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
class ProbeGeometry:
    """探针电极空间坐标与通道分组信息（供多通道空间联合分选算法使用）。"""

    channel_indices: np.ndarray  # 形状: (N,), dtype: int32
    positions_um: np.ndarray  # 形状: (N, 2), dtype: float32
    group_ids: np.ndarray | None = None  # 形状: (N,), dtype: int32

    def validate(self) -> None:
        """校验探针坐标数组的维度、数据类型与通道长度一致性。"""
        if self.channel_indices.ndim != 1:
            shape = self.channel_indices.shape
            raise ValueError(f"channel_indices 必须为 1D 数组，实际形状为 {shape}")
        if self.channel_indices.dtype != np.int32:
            raise ValueError(f"channel_indices 必须为 int32，实际为 {self.channel_indices.dtype}")
        if self.positions_um.ndim != 2 or self.positions_um.shape[1] != 2:
            raise ValueError(
                f"positions_um 必须为 (N, 2) 数组，实际形状为 {self.positions_um.shape}"
            )
        if self.positions_um.dtype != np.float32:
            raise ValueError(f"positions_um 必须为 float32，实际为 {self.positions_um.dtype}")
        if self.positions_um.shape[0] != self.channel_indices.shape[0]:
            raise ValueError("positions_um 行数必须与 channel_indices 长度一致")
        if self.group_ids is not None:
            if self.group_ids.ndim != 1 or self.group_ids.dtype != np.int32:
                raise ValueError("group_ids 必须为 1D int32 数组")
            if self.group_ids.shape[0] != self.channel_indices.shape[0]:
                raise ValueError("group_ids 长度必须与 channel_indices 一致")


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
    """从通道波形中截取并对齐的 Spike 片段（单位：µV）。"""

    timestamp: int
    channel_index: int
    waveform_uv: np.ndarray  # 形状: (W,), dtype: float32
    unit_id: int = 0  # 0 表示未分选或离群噪声
    feature_coords: np.ndarray | None = None  # 可选 2D/低维特征坐标，形状: (D,), dtype: float32

    def validate(self) -> None:
        """校验波形片段及可选特征坐标的维度与数据类型。"""
        if self.waveform_uv.ndim != 1:
            raise ValueError(f"waveform_uv 必须为 1D 数组，实际形状为 {self.waveform_uv.shape}")
        if self.waveform_uv.dtype != np.float32:
            raise ValueError(f"waveform_uv 必须为 float32，实际为 {self.waveform_uv.dtype}")
        if self.feature_coords is not None:
            if self.feature_coords.ndim != 1:
                raise ValueError(
                    f"feature_coords 必须为 1D 数组，实际形状为 {self.feature_coords.shape}"
                )
            if self.feature_coords.dtype != np.float32:
                raise ValueError(
                    f"feature_coords 必须为 float32，实际为 {self.feature_coords.dtype}"
                )


@dataclass(slots=True)
class UnitTemplate:
    """校准阶段生成的单神经元模板及实时匹配边界（算法无关抽象）。"""

    channel_index: int
    unit_id: int
    mean_waveform_uv: np.ndarray
    feature_center: np.ndarray | None = None
    max_distance: float = 0.0
    firing_rate_hz: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
