"""离线 1024 通道 RHD 合成数据源，用于无硬件环境下的开发与自动测试。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import numpy as np

from ..core.ring_buffer import BoundedRingBuffer
from ..core.types import AcquisitionMetadata, ChannelConfig, SpikeEvent, WaveformBlock
from .base import BaseDataSource


def _build_synthetic_templates(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """生成 2 种形态明显不同的 60 点合成 Spike 模板（约 2 ms @ 30 kHz，峰值对齐在索引 20）。"""
    t = np.arange(60, dtype=np.float32) - 20.0
    # 单元 1：较窄的双相负向尖峰（约 -130 µV）
    unit1 = -130.0 * np.exp(-0.5 * (t / 3.0) ** 2) + 38.0 * np.exp(-0.5 * ((t - 8.0) / 4.5) ** 2)
    # 单元 2：更宽更深的三相尖峰（约 -220 µV，含前向正偏转）
    unit2 = (
        30.0 * np.exp(-0.5 * ((t + 7.0) / 3.0) ** 2)
        - 220.0 * np.exp(-0.5 * (t / 5.5) ** 2)
        + 65.0 * np.exp(-0.5 * ((t - 13.0) / 6.0) ** 2)
    )
    jitter = rng.normal(0.0, 2.0, size=60).astype(np.float32)
    return (unit1 + jitter).astype(np.float32), (unit2 + jitter).astype(np.float32)


class MockDataSource(BaseDataSource):
    """无需真机即可模拟 1024 通道 Intan RHX 数据流的测试数据源。"""

    def __init__(
        self,
        num_channels: int = 1024,
        sample_rate_hz: float = 30000.0,
        block_size: int = 128,
        active_channels: Sequence[int] | None = None,
        noise_std_uv: float = 8.0,
        spike_prob_per_block: float = 0.25,
        realtime: bool = True,
        seed: int = 42,
        waveform_buffer_capacity: int = 512,
        spike_buffer_capacity: int = 16384,
    ) -> None:
        self._num_channels = num_channels
        self._sample_rate_hz = sample_rate_hz
        self._block_size = block_size
        self._noise_std_uv = noise_std_uv
        self._spike_prob_per_block = spike_prob_per_block
        self._realtime = realtime
        self._rng = np.random.default_rng(seed)
        # 与可见波形的生成解耦，相同种子下换组不能改变全局发放率排行。
        self._event_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])

        default_active = list(range(min(16, num_channels)))
        self._active_channels = (
            list(active_channels) if active_channels is not None else default_active
        )
        self._thresholds_uv: dict[int, float] = {ch: -50.0 for ch in range(num_channels)}

        self._waveform_buffer: BoundedRingBuffer[WaveformBlock] = BoundedRingBuffer(
            waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[SpikeEvent] = BoundedRingBuffer(spike_buffer_capacity)

        self._connected = False
        self._running = False
        self._sample_cursor = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._unit1_template, self._unit2_template = _build_synthetic_templates(self._rng)

    def connect(self) -> AcquisitionMetadata:
        channels = [
            ChannelConfig(
                channel_index=idx,
                native_name=f"{chr(65 + idx // 128)}-{idx % 128:03d}",
                port=chr(65 + idx // 128),
                threshold_uv=self._thresholds_uv[idx],
            )
            for idx in range(self._num_channels)
        ]
        if not self._connected:
            self._sample_cursor = 0
            self._waveform_buffer = BoundedRingBuffer(self._waveform_buffer.capacity)
            self._spike_buffer = BoundedRingBuffer(self._spike_buffer.capacity)
        self._connected = True
        return AcquisitionMetadata(
            sample_rate_hz=self._sample_rate_hz,
            num_channels=self._num_channels,
            channels=channels,
            source_name="MockIntanRHX",
        )

    def disconnect(self) -> None:
        self.stop_acquisition()
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def start_acquisition(self) -> None:
        if not self._connected:
            raise RuntimeError("请先调用 connect() 连接数据源，再启动采集。")
        if self._running:
            return
        self._waveform_buffer.clear()
        self._spike_buffer.clear()
        self._stop_event.clear()
        self._running = True
        self._worker = threading.Thread(
            target=self._run_loop, name="MockDataSourceThread", daemon=True
        )
        self._worker.start()

    def stop_acquisition(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._worker = None

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        validated = [int(ch) for ch in channel_indices]
        for ch in validated:
            if ch < 0 or ch >= self._num_channels:
                raise ValueError(f"通道索引 {ch} 越界，合法范围为 [0, {self._num_channels})")
        with self._lock:
            if self._active_channels != validated:
                self._active_channels = validated
                self._waveform_buffer.clear()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if channel_index < 0 or channel_index >= self._num_channels:
            raise ValueError(f"通道索引 {channel_index} 越界")
        with self._lock:
            self._thresholds_uv[channel_index] = float(threshold_uv)

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        return self._waveform_buffer.pop_all(max_blocks)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        return self._spike_buffer.pop_all(max_events)

    @property
    def pending_waveform_blocks(self) -> int:
        return self._waveform_buffer.size

    def get_drop_counts(self) -> tuple[int, int]:
        """返回波形块丢弃量和轻量事件覆盖量。"""
        blocks = self._waveform_buffer.dropped_count
        return blocks, self._spike_buffer.dropped_count

    def get_dropped_count(self) -> int:
        return sum(self.get_drop_counts())

    def _run_loop(self) -> None:
        block_duration = self._block_size / self._sample_rate_hz
        deadline = time.perf_counter()
        while not self._stop_event.is_set():
            self._emit_one_block()
            if self._realtime:
                # 按采样时钟定时，避免每次等待的调度误差持续累积。
                deadline += block_duration
                now = time.perf_counter()
                if now - deadline > 0.5:
                    deadline = now
                self._stop_event.wait(max(0.0, deadline - now))
            else:
                self._stop_event.wait(0.0005)

    def _emit_one_block(self) -> None:
        with self._lock:
            active = list(self._active_channels)

        ts_start = self._sample_cursor
        self._sample_cursor += self._block_size

        # 先生成全阵列事件，只为观察通道渲染对应波形。两路使用同一个峰值时间。
        firing = self._event_rng.random(self._num_channels) < self._spike_prob_per_block
        peaks = self._event_rng.integers(
            20 if self._block_size >= 64 else 0,
            self._block_size - 41 if self._block_size >= 64 else self._block_size,
            size=self._num_channels,
        )
        for ch in np.flatnonzero(firing).tolist():
            self._spike_buffer.push(
                SpikeEvent(timestamp=ts_start + int(peaks[ch]), channel_index=ch)
            )

        if active:
            channel_indices = np.asarray(active, dtype=np.int32)
            samples = self._rng.normal(
                0.0, self._noise_std_uv, size=(len(active), self._block_size)
            ).astype(np.float32)

            # 当块长度 >= 64 时，在各通道安全区间内随机偏移注入异步合成 Spike，避免人工齐步碰撞
            if self._block_size >= 64:
                for row_idx, ch_idx in enumerate(active):
                    if not firing[ch_idx]:
                        continue
                    template = (
                        self._unit1_template if self._rng.random() < 0.5 else self._unit2_template
                    )
                    start = int(peaks[ch_idx]) - 20
                    samples[row_idx, start : start + len(template)] += template * self._rng.uniform(
                        0.92, 1.08
                    )

            block = WaveformBlock(
                timestamp_start=ts_start,
                sample_rate_hz=self._sample_rate_hz,
                channel_indices=channel_indices,
                samples_uv=samples,
            )
            with self._lock:
                if active == self._active_channels:
                    self._waveform_buffer.push(block)
