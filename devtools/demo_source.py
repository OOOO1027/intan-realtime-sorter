"""Development-only synthetic voltage and array-wide event source."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.core.types import (
    AcquisitionMetadata,
    ChannelConfig,
    SpikeEvent,
    WaveformBlock,
)
from intan_realtime_sorter.sorting.validity import settling_samples

from .replay_source import _ClockedSource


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


@dataclass(slots=True)
class _DemoBlock(WaveformBlock):
    filter_reset_samples: int


class SyntheticDemoSource(_ClockedSource):
    """Generate matched spikes and voltage without rendering all 1024 traces."""

    def __init__(
        self,
        num_channels: int = 64,
        scenario: str = "standard_2unit",
        speed: float = 1.0,
        sample_rate_hz: float = 30000.0,
        block_size: int = 128,
        seed: int = 42,
    ) -> None:
        super().__init__(speed)
        if scenario not in (
            "standard_2unit",
            "harmonic_50hz",
            "stim_artifact_and_bad_ch",
            "pure_noise",
        ):
            raise ValueError("Unknown scenario")
        if not 1 <= num_channels <= 1024 or block_size < 60:
            raise ValueError("Invalid channel count or block size")
        self.scenario = scenario
        self.seed = seed
        self._fs = sample_rate_hz
        self._size = block_size
        self._n = num_channels
        self._rng = np.random.default_rng(seed)
        self._sos = signal.butter(3, [300, 3000], fs=self._fs, btype="bandpass", output="sos")
        a, b = _build_synthetic_templates(self._rng)
        self._templates = np.stack([a, b, np.roll(a, -3) * 0.75])
        self._rates = np.clip(self._rng.lognormal(3.2, 0.5, num_channels), 5, 85)
        self._rates *= 1 + 0.2 * np.sin(np.arange(num_channels) // 128)
        self._sigma = self._rng.uniform(8, 12, num_channels)
        self._units = self._rng.choice([1, 2, 3], num_channels, p=[0.1, 0.8, 0.1])
        self._units[0] = 2
        self._rates[0] = 65.0
        self._bad = np.zeros(num_channels, int)
        if scenario != "pure_noise":
            count = round(num_channels * (0.14 if scenario == "stim_artifact_and_bad_ch" else 0.03))
            self._bad[np.linspace(1, num_channels - 1, count, dtype=int)] = 1 + np.arange(count) % (
                3 if scenario == "stim_artifact_and_bad_ch" else 2
            )
        self._impedances = {
            i: [(350000.0, -36.0), (3e6, -80.0), (2000.0, -5.0), (350000.0, -36.0)][k]
            for i, k in enumerate(self._bad)
        }

    def connect(self) -> AcquisitionMetadata:
        """Initialize the independent full-array event buffer."""
        channels = [
            ChannelConfig(i, f"{chr(65 + i // 128)}-{i % 128:03d}", chr(65 + i // 128))
            for i in range(self._n)
        ]
        self._meta = AcquisitionMetadata(self._fs, self._n, channels, self.scenario)
        self._active = np.arange(min(16, self._n), dtype=np.int32)
        self._events = BoundedRingBuffer[SpikeEvent](131072)
        self._pos = 0
        self._zi = None
        self._connected = True
        return self._meta

    def _read_block(self) -> WaveformBlock:
        rng = self._rng
        ids = self._active
        n = self._size
        reset = settling_samples(self._sos) if self._zi is None else 0
        x = self._filter(rng.normal(size=(len(ids), n)) * self._sigma[ids, None] * 2.32)
        t = np.arange(self._pos, self._pos + n)
        if self.scenario != "pure_noise":
            hit = np.flatnonzero(
                (rng.random(self._n) < self._rates * n / self._fs) & (self._bad == 0)
            )
            offsets = rng.integers(20, n - 39, len(hit))
            units = rng.integers(self._units[hit])
            rows = {ch: i for i, ch in enumerate(ids)}
            for ch, k, u in zip(hit, offsets, units):
                wave = self._templates[u]
                if wave.min() <= self._meta.channels[ch].threshold_uv:
                    self._events.push(SpikeEvent(self._pos + int(k), int(ch)))
                if ch in rows:
                    x[rows[ch], k - 20 : k + 40] += wave
            bad = self._bad[ids]
            x[bad == 1] *= 7
            x[bad == 2] *= 0.02
            x[bad == 3] = 6390.0
            if self.scenario == "harmonic_50hz":
                x += 12 * np.sin(2 * np.pi * np.arange(350, 951, 100)[:, None] * t / self._fs).sum(
                    axis=0
                )
            if self.scenario == "stim_artifact_and_bad_ch":
                x[:, (t % round(self._fs * 0.1)) < 4] -= 120.0
        self._pos += n
        return _DemoBlock(self._pos - n, self._fs, ids.copy(), x, reset)

    def get_source_info(self) -> dict:
        """Identify the generated stream and its causal noise filter."""
        return dict(
            super().get_source_info(), kind="simulation", scenario=self.scenario, seed=self.seed,
            detection={"provider": "generator", "band_hz": [300, 3000],
                       "filter": "Butterworth noise", "order": 3, "sos_sections": len(self._sos),
                       "settling_samples": settling_samples(self._sos)},
        )

    def rx_stats(self) -> dict:
        """Expose independent full-array source coverage, including silent channels."""
        return dict(
            super().rx_stats(),
            received_sample=self._pos,
            received_clock_id=0,
            spike_channels=tuple(range(self._n)),
            spike_dropped_events=self._events.dropped_count,
        )

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        """Read simulated event packets for all enabled electrodes."""
        return self._events.pop_all(max_events)

    read_spike_events = poll_spike_events
