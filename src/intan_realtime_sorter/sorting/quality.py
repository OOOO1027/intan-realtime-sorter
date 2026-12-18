"""Unit evidence on non-overlapping sample intervals."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

Span = tuple[int, int]
GRADES = ("SUA", "MUA", "NOISE", "INSUFFICIENT", "PENDING", "BAD_CHANNEL")


class Timing(NamedTuple):
    """Sample-based event rate, occupancy and within-group intervals."""

    local_rate_hz: float | None
    occupied_windows: int
    valid_windows: int
    occupancy_2ms: float | None
    isi_violations: int
    isi_pairs: int
    isi_violation_fraction: float | None
    isi_violation_ratio: float | None


def timing(
    peaks: Sequence[int],
    spans: Sequence[Span],
    origin: int,
    fs: float,
) -> Timing:
    """Use a common 2 ms grid, excluding incomplete windows and cross-gap pairs."""
    ts = np.sort(np.asarray(peaks, dtype=np.int64))
    # 先减绝对起点，再做整数运算，非整点宽的窗也不累积舍入误差。
    numer, denom = float(fs).as_integer_ratio()
    scale = 500 * denom
    # 小数采样率的分母可达 2**41，乘法中间值必须用 Python 整数。
    origin = int(origin)
    windows = np.fromiter(
        (((int(t) - origin) * scale) // numer for t in ts), dtype=np.int64, count=len(ts)
    )
    occupied = valid = violations = pairs = samples = count = 0
    for start, end in spans:
        samples += end - start
        left, right = np.searchsorted(ts, [start, end])
        count += int(right - left)
        intervals = np.diff(ts[left:right])
        violations += int(np.count_nonzero(intervals * 500 < fs))
        pairs += len(intervals)
        first = ((int(start) - origin - 1) * scale) // numer + 1
        stop = ((int(end) - origin) * scale) // numer
        valid += max(0, stop - first)
        ids = windows[left:right]
        occupied += len(np.unique(ids[(ids >= first) & (ids < stop)]))
    return _summary(fs, samples, count, occupied, valid, violations, pairs)


def _summary(
    fs: float, samples: int, count: int, occupied: int, valid: int, violations: int, pairs: int
) -> Timing:
    rate = count * fs / samples if samples else None
    fraction = violations / pairs if pairs else None
    chance = -math.expm1(-0.002 * rate) if rate else None
    return Timing(
        rate,
        occupied,
        valid,
        occupied / valid if valid else None,
        violations,
        pairs,
        fraction,
        fraction / chance if pairs and chance else None,
    )


class Exposure:
    """Incremental sample coverage and complete windows on the epoch grid."""

    def __init__(self, origin: int, fs: float) -> None:
        self.origin = origin
        self.fs = fs
        self._numer, denom = float(fs).as_integer_ratio()
        self._scale = 500 * denom
        self.spans: list[Span] = []
        self.samples = 0
        self._closed_windows = 0

    def window(self, t: int) -> int:
        """Use the original rational grid, even at 22050 Hz."""
        return (t - self.origin) * self._scale // self._numer

    def _complete(self) -> int:
        if not self.spans:
            return 0
        a, b = self.spans[-1]
        return max(0, self.window(b) - self.window(a - 1) - 1)

    def extend(self, start: int, end: int) -> None:
        """Merge sorted, possibly overlapping observations for the same scope."""
        if self.spans and start <= self.spans[-1][1]:
            a, b = self.spans[-1]
            if b < end:
                self.spans[-1] = (a, end)
                self.samples += end - b
        else:
            self._closed_windows += self._complete()
            self.spans.append((start, end))
            self.samples += end - start

    @property
    def valid(self) -> int:
        """Count only windows whose right edge is already known."""
        return self._closed_windows + self._complete()


class PeakTally(NamedTuple):
    """Evidence that stays valid when only the exposure duration changes."""

    count: int
    occupied: int
    violations: int
    pairs: int

    def result(self, fs: float, samples: int, valid: int) -> Timing:
        """Use the exposure at the requested sample cut, even for retired groups."""
        return _summary(fs, samples, self.count, self.occupied, valid, self.violations, self.pairs)


class PeakCounts:
    """Count ordered detections, keeping only the last possibly incomplete window."""

    def __init__(self, exposure: Exposure) -> None:
        self.exposure = exposure
        self._count = self._pairs = self._violations = self._occupied = 0
        self._last = 0
        self._span = -1
        self._window: int | None = None

    def _complete(self) -> bool:
        if self._window is None:
            return False
        start, end = self.exposure.spans[self._span]
        return self.exposure.window(start - 1) < self._window < self.exposure.window(end)

    def add(self, sample: int) -> None:
        """Exclude peaks outside exposure and never join pairs across gaps."""
        spans = self.exposure.spans
        if not spans:
            return
        pos = len(spans) - 1
        if sample < spans[-1][0]:
            pos = bisect_right(spans, (sample, math.inf)) - 1
        if pos < 0 or sample >= spans[pos][1]:
            return
        if self._count and sample < self._last:
            raise ValueError(f"峰时间倒序：{sample} < {self._last}")
        if self._span == pos:
            self._pairs += 1
            self._violations += (sample - self._last) * 500 < self.exposure.fs
        self._count += 1
        win = self.exposure.window(sample)
        if self._window != win or self._span != pos:
            self._occupied += self._complete()
        self._window, self._span, self._last = win, pos, sample

    @property
    def open_window(self) -> bool:
        """Only the final window of the last span can still become complete."""
        e = self.exposure
        return (
            self._window is not None
            and self._span == len(e.spans) - 1
            and self._window >= e.window(e.spans[-1][1])
        )

    def tally(self) -> PeakTally:
        """Freeze counters without tying them to the current observation time."""
        return PeakTally(
            self._count, self._occupied + self._complete(), self._violations, self._pairs
        )

    def result(self) -> Timing:
        """Close a partial window only when coverage has caught up."""
        e = self.exposure
        return self.tally().result(e.fs, e.samples, e.valid)


class PolarityState(NamedTuple):
    """Last retained peaks (sample relative to the cut, height) before the overlap."""

    positive: tuple[int, float] | None = None
    negative: tuple[int, float] | None = None


def _crossing_peaks(
    x: np.ndarray, limits: np.ndarray, fs: float, lo: int, hi: int,
    previous: tuple[int, float] | None,
) -> tuple[np.ndarray, tuple[int, float] | None]:
    # 向前留出找峰和回弹各 1.5 ms。按过线时刻续算，不能从缓存首点重新合并长串。
    overlap = math.ceil(0.003 * fs)
    first = max(1, lo - overlap) if previous is not None else 1
    crossings = np.flatnonzero(
        (x[first - 1 : -1] < limits[first:]) & (x[first:] >= limits[first:])
    ) + first
    search = max(1, int(fs * 0.0015))
    refractory = max(1, int(fs * 0.001))
    peaks: list[int] = []
    if previous is not None:
        sample, height = previous
        peaks.append(lo + sample)
    carry = None
    for i in crossings.tolist():
        peak = i + int(np.argmax(x[i : i + search]))
        if peaks and peak - peaks[-1] < refractory:
            if x[peak] <= height:
                continue
            peaks[-1] = peak
        else:
            peaks.append(peak)
        height = x[peak]
        if i < hi - overlap:
            carry = (peak - hi, height)
    return np.asarray(peaks, dtype=np.int64), carry


def polarity_window(
    x: np.ndarray, fs: float, thresholds: np.ndarray, lo: int, hi: int,
    previous: PolarityState,
) -> tuple[int, int, PolarityState]:
    """Resume both crossing chains and count only peaks inside the given sample cut."""
    limits = np.abs(thresholds)
    neg, negative = _crossing_peaks(-x, limits, fs, lo, hi, previous.negative)
    pos, positive = _crossing_peaks(x, limits, fs, lo, hi, previous.positive)
    pos = pos[(pos >= lo) & (pos < hi)]
    left = np.searchsorted(neg, pos - round(0.0015 * fs))
    right = np.searchsorted(neg, pos + round(0.0003 * fs), "right")
    return (
        int(np.sum(left == right)),
        int(np.sum((neg >= lo) & (neg < hi))),
        PolarityState(positive, negative),
    )


def polarity_counts(
    x: np.ndarray,
    fs: float,
    thresholds: np.ndarray,
    lo: int = 0,
    hi: int | None = None,
) -> tuple[int, int]:
    """Count positive and negative crossings with both rebound limits included."""
    end = len(x) if hi is None else hi
    pos, neg, _ = polarity_window(x, fs, thresholds, lo, end, PolarityState())
    return pos, neg


def grade_unit(
    bad: bool,
    n: int,
    symmetry: float | None,
    snr: float | None,
    ratio: float | None,
) -> tuple[str, str]:
    """Apply the impedance, evidence, polarity, SNR and refractory checks in order."""
    if bad:
        return "BAD_CHANNEL", "开路、短路或持续异常波形"
    if n < 50:
        return "INSUFFICIENT", "样本不足 50 峰"
    if symmetry is not None and symmetry > 0.5:
        return "NOISE", "正负对称比 > 0.5"
    if snr is None or symmetry is None or ratio is None:
        return "PENDING", "缺少噪声、正负峰或组内间隔测量"
    if snr >= 4 and ratio <= 0.5:
        return "SUA", "良好分离，信噪比 ≥ 4 且 ISI 违例比 ≤ 0.5"
    return "MUA", "多单元，信噪比 < 4 或 ISI 违例比 > 0.5"
