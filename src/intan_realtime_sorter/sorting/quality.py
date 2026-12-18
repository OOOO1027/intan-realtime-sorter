"""Unit evidence on non-overlapping sample intervals."""

from __future__ import annotations

import math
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


def _crossing_peaks(x: np.ndarray, limits: np.ndarray, fs: float) -> np.ndarray:
    # 与离线质检相同，一次上穿只取 1.5 ms 内最高点，1 ms 内保留较大的峰。
    crossings = np.flatnonzero((x[:-1] < limits[1:]) & (x[1:] >= limits[1:])) + 1
    search = max(1, int(fs * 0.0015))
    refractory = max(1, int(fs * 0.001))
    peaks: list[int] = []
    for i in crossings.tolist():
        peak = i + int(np.argmax(x[i : i + search]))
        if peaks and peak - peaks[-1] < refractory:
            if x[peak] > x[peaks[-1]]:
                peaks[-1] = peak
        else:
            peaks.append(peak)
    return np.asarray(peaks, dtype=np.int64)


def polarity_counts(
    x: np.ndarray,
    fs: float,
    thresholds: np.ndarray,
    lo: int = 0,
    hi: int | None = None,
) -> tuple[int, int]:
    """Count positive and negative crossings with both rebound limits included."""
    limits = np.abs(thresholds)
    neg = _crossing_peaks(-x, limits, fs)
    pos = _crossing_peaks(x, limits, fs)
    hi = len(x) if hi is None else hi
    pos = pos[(pos >= lo) & (pos < hi)]
    left = np.searchsorted(neg, pos - round(0.0015 * fs))
    right = np.searchsorted(neg, pos + round(0.0003 * fs), "right")
    return int(np.sum(left == right)), int(np.sum((neg >= lo) & (neg < hi)))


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
