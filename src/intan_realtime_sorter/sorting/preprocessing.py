"""Causal preprocessing in microvolts. Channel masks are True for exclusions."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..core.types import WaveformBlock
from .validity import Interval, at_rail, settling_samples, voltage


def classify_channel_impedance(mag_ohm: float, phase_deg: float) -> str:
    """Classify a 1 kHz measurement using both magnitude and phase."""
    if not np.isfinite(mag_ohm) or not np.isfinite(phase_deg) or mag_ohm <= 0:
        return "untested"
    if mag_ohm > 1.5e6 and phase_deg < -60:
        return "open"
    if mag_ohm < 10000 and abs(phase_deg) < 20:
        return "short"
    return "normal"


def _saturation(block: WaveformBlock, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    rails = at_rail(block, voltage(block))
    counts = np.count_nonzero(rails[:, start:end], axis=1)
    # 判定单位是原处理块，测噪声在块中途换秒时不能改变分母。
    total = counts if end - start == rails.shape[1] else np.count_nonzero(rails, axis=1)
    return counts, total * 1000 >= rails.shape[1]


class CommonAverageReference:
    @staticmethod
    def process(data_uv: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
        """Subtract the good-channel median when at least three rows are available."""
        good = data_uv[~bad_mask]
        return np.asarray(data_uv - (np.median(good, axis=0) if len(good) >= 3 else 0), np.float32)


class HarmonicNotchFilter:
    """Retain a stable causal filter while a narrow peak drifts within its band."""

    width_hz = 4.0
    confirmations = 3

    def __init__(self, sample_rate: float) -> None:
        self.fs = sample_rate
        self.harmonics = []
        self._pending: dict[int, tuple[float | None, int]] = {}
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
        tested = half_hot = 0
        for center in range(50, min(3000, int(self.fs / 2) - 30), 100):
            distance = abs(f - center)
            peaks = np.flatnonzero(distance <= 4.0)
            sideband = (distance >= 6.0) & (distance <= 20.0)
            midway = (distance >= 21.0) & (distance <= 29.0)
            if not (peaks.size and sideband.any() and midway.any()):
                continue
            peak = peaks[p[peaks].argmax()]
            side = np.median(p[sideband])
            half = p[midway].max()
            tested += 1
            half_hot += int(half > max(12 * side, 1e-12))
            if p[peak] > max(12 * side, 3 * half, 1e-12):
                hits.append((p[peak] / max(side, 1e-12), float(f[peak])))
        # 宽带脉冲在两个谐波中间也有大量谱线，不能给每条都下陷波。
        if tested and half_hot * 2 >= tested:
            return []
        return sorted(hz for _, hz in sorted(hits, reverse=True)[:20])

    def update(self, hits: list[float]) -> None:
        """Confirm additions, removals and out-of-band retunes on successive spectra."""
        # 每个奇次谐波搜索区只可能有一个候选。带内比较始终以在用中心为准。
        active = {int(f // 100): f for f in self.harmonics}
        found = {int(f // 100): f for f in hits}
        pending = {}
        radius = self.width_hz / 2
        for band in sorted(active.keys() | found.keys()):
            old, new = active.get(band), found.get(band)
            if old is not None and new is not None and abs(old - new) <= radius:
                continue
            previous, count = self._pending.get(band, (new, 0))
            if (previous is None) != (new is None) or (
                previous is not None and new is not None and abs(previous - new) > radius
            ):
                count = 0
            if count + 1 < self.confirmations:
                pending[band] = (new, count + 1)
            elif new is None:
                del active[band]
            else:
                active[band] = new
        # 预读使用浅副本，不能原地改正式处理的连续计数。
        self._pending = pending
        self.set_harmonics(sorted(active.values()))

    def set_harmonics(self, frequencies: list[float]) -> None:
        """Rebuild SOS state only when the measured line list changes."""
        if self.harmonics == frequencies:
            return
        # 只给新增谱线置零，保留上一个输入块已经建立的滤波状态。
        if self._zi is not None:
            states = dict(zip(self.harmonics, self._zi))
            self._zi = np.zeros((len(frequencies), *self._zi.shape[1:]))
            for i, hz in enumerate(frequencies):
                if hz in states:
                    self._zi[i] = states[hz]
        self.harmonics = list(frequencies)
        self._sos = (
            np.vstack([
                signal.tf2sos(*signal.iirnotch(f, f / self.width_hz, self.fs))
                for f in frequencies
            ])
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
class ProcessedBlock:
    """One interval with a constant reference set and channel validity."""

    block: WaveformBlock
    masked: frozenset[int]
    saturated: dict[int, int]
    abnormal: frozenset[int]
    persistent_faults: frozenset[int]
    reference: tuple[int, ...]
    harmonics: tuple[float, ...]
    updates: dict[int, float]
    masked_bad_channels: frozenset[int] = frozenset()
    intervals: tuple[Interval, ...] = ()
    warmup_remaining: int = 0
    wide_channels: tuple[int, ...] | None = None


class _CheckedBlock(WaveformBlock):
    # 原始电压已检查，不能在分选器里再按滤波后的过阈峰剔除一次。
    raw_checked = True


class OnlinePreprocessor:
    """Learn the next second's filter and MAD from consecutive past samples only."""

    def __init__(
        self,
        sample_rate: float,
        classes: dict[int, str],
        *,
        harmonic_notch: bool = True,
        car: bool = True,
        mask_bad_channels: bool = True,
    ) -> None:
        self.fs = sample_rate
        self.classes = classes
        self.harmonic_notch = harmonic_notch
        self.car = car
        self.mask_bad_channels = mask_bad_channels
        self.window = max(1, round(sample_rate))
        self._ids: tuple[int, ...] = ()
        self._next: int | None = None
        self._preview: tuple[WaveformBlock, OnlinePreprocessor, list[ProcessedBlock]] | None = None
        self.notch = HarmonicNotchFilter(sample_rate)
        self.automatic = False
        self.manual: set[int] = set()
        self.raw_jumps: tuple[Interval, ...] = ()
        self._warm_until = 0
        self._estimated: set[int] = set()
        self._used = 0
        self._parts: list[tuple[np.ndarray, np.ndarray]] = []

    @property
    def abnormal_channels(self) -> set[int]:
        """Return persistent waveform faults for raw synchrony checks."""
        if not self._ids:
            return set()
        return {self._ids[i] for i in np.flatnonzero(self._abnormal)}

    def reset_estimates(self) -> None:
        """Wait for the next valid estimate when automatic detection is rearmed."""
        self._estimated.clear()
        self._preview = None

    def _reset(self, ids: tuple[int, ...]) -> None:
        self._ids = ids
        self._classes = np.array([self.classes.get(i, "untested") for i in ids])
        self._bad = np.isin(self._classes, ("short", "open"))
        self._abnormal = np.zeros(len(ids), bool)
        self._artifact = np.zeros(len(ids), bool)
        self.notch = HarmonicNotchFilter(self.fs)
        self._used = 0
        self._parts = []

    def preview(self, block: WaveformBlock) -> WaveformBlock | None:
        """Filter a borrowed tail without committing any sample twice."""
        if self._next != block.timestamp_start or self._ids != tuple(
            block.channel_indices.tolist()
        ):
            return None
        # 只借用副本的输出。直到同一包正式进入分选，才接纳测谱、参考与阈值状态。
        self._preview = None
        trial = copy(self)
        trial.raw_jumps = ()
        trial._parts = self._parts.copy()
        trial._estimated = self._estimated.copy()
        trial._artifact = self._artifact.copy()
        trial._abnormal = self._abnormal.copy()
        trial.notch = copy(self.notch)
        parts = trial.process(block)
        self._preview = (block, trial, parts)
        if len(parts) == 1:
            return parts[0].block
        x = np.hstack([part.block.samples_uv for part in parts])
        return WaveformBlock(block.timestamp_start, self.fs, block.channel_indices, x)

    def process(self, block: WaveformBlock) -> list[ProcessedBlock]:
        """Return each validity interval separately, including splits inside a packet."""
        preview, self._preview = self._preview, None
        if (preview is not None and preview[0] is block and not self.raw_jumps
                and preview[1].manual == self.manual
                and preview[1].automatic == self.automatic):
            _, trial, parts = preview
            self._next, self._used, self._parts = trial._next, trial._used, trial._parts
            self._artifact, self._abnormal = trial._artifact, trial._abnormal
            self.notch = trial.notch
            self._estimated, self._warm_until = trial._estimated, trial._warm_until
            return parts
        ids = tuple(block.channel_indices.tolist())
        if self._ids != ids or self._next != block.timestamp_start:
            self._reset(ids)
            self._warm_until = block.timestamp_start
            self._estimated = set()
        if reset := getattr(block, "filter_reset_samples", 0):
            self._warm_until = max(self._warm_until, block.timestamp_start + reset)
        out = []
        start = 0
        while start < block.samples_uv.shape[1]:
            end = min(block.samples_uv.shape[1], start + self.window - self._used)
            out.append(self._part(block, start, end))
            start = end
        self._next = block.timestamp_start + start
        return out

    def _part(
        self,
        block: WaveformBlock,
        start: int,
        end: int,
    ) -> ProcessedBlock:
        x, channels = block.samples_uv[:, start:end], block.channel_indices
        counts, saturated = _saturation(block, start, end)
        masked_bad = (self._bad | self._abnormal) & self.mask_bad_channels
        invalid = saturated | masked_bad
        excluded = self._bad | self._abnormal | saturated
        reference = (self._classes == "normal") & ~excluded
        ref_ids = ()
        notch = self.notch
        harmonics = tuple(notch.harmonics)
        a, b = block.timestamp_start + start, block.timestamp_start + end
        intervals = [
            Interval("饱和", self._ids[i], a, b) for i in np.flatnonzero(saturated)
        ]
        waiting = set()
        if self.automatic:
            waiting = set(self._ids) - self._estimated - self.manual
            waiting.difference_update(channels[masked_bad].tolist())
        if a < self._warm_until:
            intervals.append(Interval("预热", None, a, min(b, self._warm_until)))
        if waiting and b > self._warm_until:
            intervals.extend(
                Interval("预热", ch, max(a, self._warm_until), b) for ch in sorted(waiting)
            )
        clean = notch.process(x, channels)
        if self.car and reference.sum() >= 3:
            ref_ids = tuple(sorted(channels[reference].tolist()))
            clean = CommonAverageReference.process(clean, ~reference)
        faults = self._abnormal.copy()
        updates = {}
        magnitude = np.abs(x)
        self._artifact |= (np.max(magnitude, axis=1) >= 500) | saturated
        if any(w.start_sample < b and w.end_sample > a for w in self.raw_jumps):
            self._artifact[:] = True
        # 保留原有噪声保护，剔峰单独按原始跳变窗口判定。
        if len(x) >= 8:
            hits = np.count_nonzero((magnitude >= 100) & ~excluded[:, None], axis=0)
            if np.any(hits >= max(8, 0.5 * np.count_nonzero(~excluded))):
                self._artifact[:] = True
        self._parts.append((x, clean))
        self._used += end - start
        if self._used == self.window:
            updates = self._measure(channels)
            faults |= self._abnormal
            self._estimated.update(updates)
            if set(notch.harmonics).difference(harmonics):
                self._warm_until = max(self._warm_until, b + settling_samples(notch._sos))
        remaining = max(0, self._warm_until - b)
        if waiting.difference(self._estimated):
            remaining = max(remaining, self.window - self._used)
        if masked_bad.any():
            clean = clean.copy()
            clean[masked_bad] = 0
        return ProcessedBlock(
            _CheckedBlock(a, self.fs, channels, clean),
            frozenset(channels[invalid].tolist()),
            {self._ids[i]: int(counts[i]) for i in np.flatnonzero(counts)},
            frozenset(channels[faults | saturated].tolist()),
            frozenset(channels[faults].tolist()),
            ref_ids,
            harmonics,
            updates,
            frozenset(channels[masked_bad].tolist()),
            tuple(intervals), remaining, getattr(block, "wide_channels", None),
        )

    def _measure(self, channels: np.ndarray) -> dict[int, float]:
        raw, clean = zip(*self._parts)
        usable = ~self._artifact
        if self.harmonic_notch:
            probe = usable & ~self._bad & ~self._abnormal
            if probe.any():
                x = np.hstack(raw)[probe]
                self.notch.update(self.notch.detect(x))
        y = np.hstack(clean)
        center = np.median(y, axis=1, keepdims=True)
        sigma = np.median(np.abs(y - center), axis=1) / 0.6745
        # 没有有效电压或有伪迹时沿用上一条判定线，不能学成零。
        self._abnormal[usable] = (sigma[usable] < 0.5) | (sigma[usable] > 100)
        valid = usable & ~(self._abnormal | (self._bad & self.mask_bad_channels))
        updates = dict(zip(channels[valid].tolist(), sigma[valid].tolist()))
        self._used = 0
        self._parts = []
        self._artifact.fill(False)
        return updates
