"""Causal preprocessing in microvolts. Channel masks are True for exclusions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal

from ..core.types import WaveformBlock


def classify_channel_impedance(mag_ohm: float, phase_deg: float) -> str:
    """Classify a 1 kHz measurement using both magnitude and phase."""
    if not np.isfinite(mag_ohm) or not np.isfinite(phase_deg) or mag_ohm <= 0:
        return "untested"
    if mag_ohm > 1.5e6 and phase_deg < -60:
        return "open"
    if mag_ohm < 10000 and abs(phase_deg) < 20:
        return "short"
    return "normal"


def detect_saturated_channels(
    data_uv: np.ndarray, rail_uv: float = 6000.0, max_frac: float = 0.01
) -> np.ndarray:
    """Flag channels exceeding the allowed near-rail fraction."""
    return np.mean(np.abs(data_uv) >= rail_uv, axis=1) > max_frac


class CommonAverageReference:
    @staticmethod
    def process(data_uv: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
        """Subtract the good-channel median when at least three rows are available."""
        good = data_uv[~bad_mask]
        return np.asarray(data_uv - (np.median(good, axis=0) if len(good) >= 3 else 0), np.float32)


class HarmonicNotchFilter:
    def __init__(self, sample_rate: float) -> None:
        self.fs = sample_rate
        self.harmonics = []
        self._zi = None
        self._channels = None
        self._sos = None

    def detect(self, data_uv: np.ndarray) -> list[float]:
        """Find narrow odd peaks above neighboring and half-grid power."""
        if data_uv.shape[-1] < round(self.fs):
            return []
        f, p = signal.welch(data_uv, fs=self.fs, nperseg=round(self.fs))
        p = np.median(np.atleast_2d(p), axis=0)
        hits = []
        for center in range(150, min(3000, int(self.fs / 2) - 30), 100):
            distance = abs(f - center)
            peaks = np.flatnonzero(distance <= 4.0)
            sideband = (distance >= 6.0) & (distance <= 20.0)
            midway = (distance >= 21.0) & (distance <= 29.0)
            if not (peaks.size and sideband.any() and midway.any()):
                continue
            peak = peaks[p[peaks].argmax()]
            side = np.median(p[sideband])
            half = p[midway].max()
            if p[peak] > max(8 * side, 3 * half, 1e-12):
                hits.append(float(f[peak]))
        return hits

    def set_harmonics(self, frequencies: list[float]) -> None:
        """Rebuild SOS state only when the measured line list changes."""
        if self.harmonics == frequencies:
            return
        self.harmonics = list(frequencies)
        self._zi = None
        self._sos = (
            np.vstack([signal.tf2sos(*signal.iirnotch(f, f / 4, self.fs)) for f in frequencies])
            if frequencies
            else None
        )

    def process(self, data_uv: np.ndarray, channel_indices: np.ndarray | None = None) -> np.ndarray:
        """Advance independent causal states across adjacent blocks."""
        channels = (
            tuple(channel_indices) if channel_indices is not None else tuple(range(len(data_uv)))
        )
        if channels != self._channels:
            self._channels = channels
            self._zi = None
        if self._sos is None:
            return data_uv.astype(np.float32, copy=False)
        if self._zi is None:
            self._zi = np.zeros((len(self._sos), len(data_uv), 2))
        out, self._zi = signal.sosfilt(self._sos, data_uv, zi=self._zi)
        return out.astype(np.float32)


@dataclass(frozen=True)
class ChannelHealth:
    impedance_class: str
    saturated: bool
    sigma_uv: float
    abnormal_noise: bool
    bad: bool
    masked: bool
    saturated_samples: int | None = None


class OnlinePreprocessor:
    """Track robust noise and adaptive line rejection on contiguous samples."""

    def __init__(
        self,
        sample_rate: float,
        impedances: dict | None = None,
        harmonic_notch: bool = False,
        car: bool = False,
        mask_bad_channels: bool = False,
    ) -> None:
        self.fs = sample_rate
        self.impedances = impedances or {}
        self.harmonic_notch = harmonic_notch
        self.car = car
        self.mask_bad_channels = mask_bad_channels
        self._ids = None
        self._next = None
        self._reset()

    def _reset(self) -> None:
        self.notch = HarmonicNotchFilter(self.fs)
        self._raw = deque()
        self._clean = deque()
        self._samples = self._since = self._since_psd = 0
        self._sigma = None

    def process(self, block: WaveformBlock) -> tuple[WaveformBlock, dict[int, ChannelHealth]]:
        """Return processed voltage and immutable health records keyed by channel."""
        ids = tuple(block.channel_indices.tolist())
        x = block.samples_uv
        n = x.shape[1]
        if ids != self._ids or self._next != block.timestamp_start:
            self._reset()
            self._ids = ids
            self._classes = [
                classify_channel_impedance(*self.impedances.get(ch, (0, 0))) for ch in ids
            ]
            self._excluded = np.array([v in ("open", "short") for v in self._classes], bool)
        window = round(self.fs)
        # 谱表只用于后续样点，超长块按更新边界拆开，不能提前使用未来样点。
        until_update = window - self._since_psd
        if self.harmonic_notch and n > until_update:
            parts = []
            counts = dict.fromkeys(ids, 0)
            for lo, hi in ((0, until_update), (until_update, n)):
                part = WaveformBlock(
                    block.timestamp_start + lo, self.fs, block.channel_indices, x[:, lo:hi]
                )
                clean, health = self.process(part)
                parts.append(clean.samples_uv)
                for ch, h in health.items():
                    counts[ch] += h.saturated_samples
            health = {ch: replace(h, saturated_samples=counts[ch]) for ch, h in health.items()}
            return WaveformBlock(
                block.timestamp_start, self.fs, block.channel_indices, np.hstack(parts)
            ), health
        self._next = block.timestamp_start + n
        self._samples += n
        self._since += n
        self._since_psd += n
        self._raw.append(x)
        while self._samples - self._raw[0].shape[1] >= window:
            self._samples -= self._raw.popleft().shape[1]
            self._clean.popleft()
        rail_counts = np.count_nonzero(np.abs(x) >= 6000.0, axis=1)
        saturated = rail_counts > 0.01 * n
        bad = self._excluded | saturated
        if self.harmonic_notch:
            x = self.notch.process(x, block.channel_indices)
            if self._since_psd >= window:
                if (~bad).any():
                    recent = np.hstack(self._raw)[~bad, -window:]
                    self.notch.set_harmonics(self.notch.detect(recent))
                self._since_psd = window // 2
        if self._sigma is not None:
            bad |= (self._sigma < 0.5) | (self._sigma > 100)
        if self.car:
            x = CommonAverageReference.process(x, bad)
        self._clean.append(x)
        if self._sigma is None or self._since >= window // 4:
            recent = np.hstack(self._clean)[:, -window:]
            center = np.median(recent, axis=1, keepdims=True)
            self._sigma = np.median(np.abs(recent - center), axis=1) / 0.6745
            self._since = 0
        abnormal = (self._sigma < 0.5) | (self._sigma > 100)
        bad = self._excluded | saturated | abnormal
        masked = bad & self.mask_bad_channels
        if masked.any():
            x = x.copy()
            x[masked] = 0
        health = {
            ch: ChannelHealth(
                self._classes[i],
                bool(saturated[i]),
                float(self._sigma[i]),
                bool(abnormal[i]),
                bool(bad[i]),
                bool(masked[i]),
                int(rail_counts[i]),
            )
            for i, ch in enumerate(ids)
        }
        return WaveformBlock(block.timestamp_start, self.fs, block.channel_indices, x), health
