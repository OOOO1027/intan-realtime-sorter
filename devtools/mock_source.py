"""离线 1024 通道 RHD 合成数据源，用于无硬件环境下的开发与自动测试。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import numpy as np

from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.core.types import (
    AcquisitionMetadata,
    ChannelConfig,
    SpikeEvent,
    WaveformBlock,
)
from intan_realtime_sorter.io.base import BaseDataSource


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
            self._active_channels = validated

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if channel_index < 0 or channel_index >= self._num_channels:
            raise ValueError(f"通道索引 {channel_index} 越界")
        with self._lock:
            self._thresholds_uv[channel_index] = float(threshold_uv)

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        return self._waveform_buffer.pop_all(max_blocks)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        return self._spike_buffer.pop_all(max_events)

    def get_dropped_count(self) -> int:
        return self._waveform_buffer.dropped_count + self._spike_buffer.dropped_count

    def _run_loop(self) -> None:
        block_duration = self._block_size / self._sample_rate_hz
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            self._emit_one_block()
            if self._realtime:
                elapsed = time.perf_counter() - t0
                sleep_s = block_duration - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
            else:
                time.sleep(0.0005)

    def _emit_one_block(self) -> None:
        with self._lock:
            active = list(self._active_channels)

        ts_start = self._sample_cursor
        self._sample_cursor += self._block_size

        if active:
            channel_indices = np.asarray(active, dtype=np.int32)
            samples = self._rng.normal(
                0.0, self._noise_std_uv, size=(len(active), self._block_size)
            ).astype(np.float32)

            # 当块长度 >= 64 时，在各通道安全区间内随机偏移注入异步合成 Spike，避免人工齐步碰撞
            if self._block_size >= 64:
                max_peak = max(20, self._block_size - 42)
                min_peak = min(20, max_peak)
                for row_idx, ch_idx in enumerate(active):
                    if self._rng.random() < self._spike_prob_per_block:
                        peak_offset = (
                            int(self._rng.integers(min_peak, max_peak + 1))
                            if max_peak > min_peak
                            else min_peak
                        )
                        template = (
                            self._unit1_template
                            if (self._rng.random() < 0.5)
                            else self._unit2_template
                        )
                        amp_scale = float(self._rng.uniform(0.92, 1.08))
                        start = peak_offset - 20
                        end = start + len(template)
                        samples[row_idx, start:end] += template * amp_scale
                        self._spike_buffer.push(
                            SpikeEvent(timestamp=ts_start + peak_offset, channel_index=ch_idx)
                        )

            block = WaveformBlock(
                timestamp_start=ts_start,
                sample_rate_hz=self._sample_rate_hz,
                channel_indices=channel_indices,
                samples_uv=samples,
            )
            self._waveform_buffer.push(block)

        # 随机向全 1024 通道发送稀疏后台 SpikeEvent，用于验证全局热图刷新
        num_bg_events = max(1, self._num_channels // 128)
        bg_channels = self._rng.integers(0, self._num_channels, size=num_bg_events)
        for ch in bg_channels:
            self._spike_buffer.push(
                SpikeEvent(
                    timestamp=ts_start + int(self._rng.integers(0, self._block_size)),
                    channel_index=int(ch),
                )
            )
