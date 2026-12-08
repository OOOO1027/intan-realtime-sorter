"""Intan RHX 实时 TCP 客户端骨架（实现 BaseDataSource 契约）。

主要负责人：@hllwlc
参考资料：Intan RHX TCP Control 官方文档与 Python TCP 实时推流示例脚本。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.ring_buffer import BoundedRingBuffer
from ..core.types import AcquisitionMetadata, SpikeEvent, WaveformBlock
from .base import BaseDataSource


@dataclass(slots=True)
class RHXConnectionConfig:
    """连接 Intan RHX TCP 服务的网络与标度转换参数。"""

    host: str = "127.0.0.1"
    command_port: int = 5000
    waveform_port: int = 5001
    spike_port: int = 5002
    block_size: int = 128
    adc_to_uv_scale: float = 0.195
    adc_zero_offset: int = 32768
    socket_timeout_s: float = 2.0
    waveform_buffer_capacity: int = 512
    spike_buffer_capacity: int = 16384


def format_enable_high_command(native_name: str, enabled: bool) -> str:
    """生成开关指定通道 HIGH 频段波形 TCP 输出的控制指令。"""
    flag = "true" if enabled else "false"
    return f"set {native_name}.tcpdataoutputenabledhigh {flag}"


def format_enable_spike_command(native_name: str, enabled: bool) -> str:
    """生成开关指定通道 Spike 事件 TCP 输出的控制指令。"""
    flag = "true" if enabled else "false"
    return f"set {native_name}.tcpdataoutputenabledspike {flag}"


def adc_counts_to_uv(
    raw_counts: np.ndarray,
    adc_zero_offset: int = 32768,
    adc_to_uv_scale: float = 0.195,
) -> np.ndarray:
    """将 Intan RHX TCP 流中的 uint16 原始 ADC 计数转换为 float32 微伏（µV）。"""
    centered = raw_counts.astype(np.float32) - np.float32(adc_zero_offset)
    return (centered * np.float32(adc_to_uv_scale)).astype(np.float32)


class RHXClient(BaseDataSource):
    """Intan RHX 实时 TCP 客户端（5000 控制 / 5001 波形 / 5002 Spike）。

    给 @hllwlc 的实现清单（对应 Issue #3）：
    1. 在 ``connect()`` 中连接 ``command_port``、``waveform_port`` 和 ``spike_port``，
       通过 5000 端口查询采样率及可用通道名称，构建并返回 ``AcquisitionMetadata``。
    2. 在 ``start_acquisition()`` 中开启全通道 ``tcpdataoutputenabledspike``，以及当前
       观察通道子集的 ``tcpdataoutputenabledhigh``；启动独立接收线程，线程内只用
       ``numpy.frombuffer`` 批量解包并推入 ``_waveform_buffer`` / ``_spike_buffer``。
    3. 在 ``set_active_waveform_channels()`` 中通过 5000 端口关闭旧通道子集、开启新通道
       子集的波形输出，期间不中断底层采集与录盘。
    """

    def __init__(self, config: RHXConnectionConfig | None = None) -> None:
        self.config = config or RHXConnectionConfig()
        self._waveform_buffer: BoundedRingBuffer[WaveformBlock] = BoundedRingBuffer(
            self.config.waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[SpikeEvent] = BoundedRingBuffer(
            self.config.spike_buffer_capacity
        )
        self._connected = False
        self._metadata: AcquisitionMetadata | None = None

    def connect(self) -> AcquisitionMetadata:
        raise NotImplementedError("RHXClient.connect() 尚未实现，请见 Issue #3。")

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def start_acquisition(self) -> None:
        raise NotImplementedError("RHXClient.start_acquisition() 尚未实现，请见 Issue #3。")

    def stop_acquisition(self) -> None:
        raise NotImplementedError("RHXClient.stop_acquisition() 尚未实现，请见 Issue #3。")

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        raise NotImplementedError(
            "RHXClient.set_active_waveform_channels() 尚未实现，请见 Issue #3。"
        )

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        raise NotImplementedError(
            "RHXClient.set_channel_threshold() 尚未实现，请见 Issue #3。"
        )

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        return self._waveform_buffer.pop_all(max_blocks)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        return self._spike_buffer.pop_all(max_events)

    def get_dropped_count(self) -> int:
        return self._waveform_buffer.dropped_count + self._spike_buffer.dropped_count
