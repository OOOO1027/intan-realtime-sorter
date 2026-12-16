"""Unit metrics. ISI probabilities are fractions, not percentages."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class ISIStats:
    isi_violation_count: int
    isi_valid_pairs: int
    isi_violation_rate: float


def compute_combined_isi_stats(
    per_unit_timestamps: Mapping | Iterable, sample_rate: float, refractory_ms: float = 2.0
) -> ISIStats:
    """Pool violation and pair counts without constructing cross-unit intervals."""
    groups = per_unit_timestamps
    if isinstance(groups, Mapping):
        groups = groups.values()
    count = pairs = 0
    for group in groups:
        d = np.diff(np.sort(np.asarray(group, np.int64)))
        count += int(np.count_nonzero(d * 1000 < sample_rate * refractory_ms))
        pairs += len(d)
    return ISIStats(count, pairs, count / pairs if pairs else np.nan)


@dataclass(frozen=True)
class UnitQualityMetrics(ISIStats):
    n_spikes: int
    firing_rate_hz: float
    ptp_uv: float
    peak_uv: float
    noise_sigma_uv: float
    ptp_snr: float
    peak_snr: float
    fwhm_us: float
    trough_to_peak_ms: float
    waveform_type: str
    pos_neg_symmetry_ratio: float
    isi_poisson_chance: float
    isi_poisson_ratio: float
    acg_bins_ms: np.ndarray
    acg_counts: np.ndarray
    grade_code: str
    grade: str
    grade_reason: str


def _symmetry(x: np.ndarray, fs: float, threshold: float) -> float:
    neg = find_peaks(-x, height=threshold, distance=max(1, fs * 0.001))[0]
    pos = find_peaks(x, height=threshold, distance=max(1, fs * 0.001))[0]
    if not len(neg):
        return np.nan
    left = np.searchsorted(neg, pos - round(0.0015 * fs))
    right = np.searchsorted(neg, pos + round(0.0003 * fs), "right")
    return float(np.sum(left == right) / len(neg))


def _acg(t: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(-50, 51)
    pos = np.zeros(50, np.int64)
    positive_edges = np.arange(51)
    # 每次只算第 k 个后邻，避免整场 N×N 矩阵。
    for k in range(1, len(t)):
        diff = t[k:] - t[:-k]
        near = diff <= fs * 0.05
        if not near.any():
            break
        lag = diff[near & (diff > 0)] * (1000 / fs)
        pos += np.histogram(lag, positive_edges)[0]
    return edges, np.r_[pos[::-1], pos]


def compute_unit_quality_metrics(
    timestamps_sample: np.ndarray,
    waveforms_uv: np.ndarray,
    sample_rate: float,
    noise_sigma_uv: float,
    duration_s: float,
    *,
    trace_uv: np.ndarray | None = None,
    threshold_uv: float | None = None,
    bad_channel: bool = False,
) -> UnitQualityMetrics:
    """Compute waveform, refractory, symmetry and autocorrelation diagnostics."""
    t = np.sort(np.asarray(timestamps_sample, np.int64))
    fs = sample_rate
    n = len(t)
    w = np.asarray(waveforms_uv, float)
    w = np.atleast_2d(w).mean(0) if w.size else np.zeros(1)
    i = int(w.argmin())
    peak = float(w[i])
    ptp = float(np.ptp(w))
    depth = max(0.0, -peak)
    sigma = noise_sigma_uv if noise_sigma_uv > 0 else np.nan
    snr = ptp / (2 * sigma)
    post = i + int(w[i:].argmax())
    delay = (post - i) * 1000 / fs
    pre = float(w[find_peaks(w[:i])[0]].max(initial=0))
    # 正峰超过谷深为 PS，前置局部正峰超过谷深三成为 TS，其余为 RS。
    shape = "PS" if max(pre, w[post]) > depth else "TS" if pre > 0.3 * depth else "RS"
    left = np.flatnonzero(w[:i] >= peak / 2)
    right = np.flatnonzero(w[i:] >= peak / 2)
    width = np.nan
    if depth and len(left) and len(right):
        a = left[-1]
        b = i + right[0]
        rising = a + (peak / 2 - w[a]) / (w[a + 1] - w[a])
        r = b - (w[b] - peak / 2) / (w[b] - w[b - 1])
        width = float((r - rising) * 1e6 / fs)
    rate = n / duration_s if duration_s > 0 else np.nan
    isi = compute_combined_isi_stats([t], fs)
    chance = float(-np.expm1(-0.002 * rate))
    ratio = isi.isi_violation_rate / chance if chance > 0 else np.nan
    sym = np.nan if trace_uv is None else _symmetry(trace_uv, fs, abs(threshold_uv or 3.5 * sigma))
    if bad_channel:
        grade = ("BAD_CHANNEL", "电极未接", "通道质检未通过")
    elif n < 20:
        grade = ("INSUFFICIENT", "样本不足", "少于 20 个峰")
    elif not np.isfinite(snr) or snr < 3 or sym > 0.5 or not 40 <= width <= 1500:
        grade = ("NOISE", "噪声主导", "信噪比不足、正负对称或谷宽异常")
    elif snr >= 4 and ratio <= 0.5 and isi.isi_violation_rate <= 0.02 and 0 < delay <= 1.5:
        grade = ("SUA", "良好分离 (SUA)", "高信噪比且不应期违例少")
    else:
        grade = ("MUA", "多单元 (MUA)", "未满足单单元分离标准")
    return UnitQualityMetrics(
        isi.isi_violation_count,
        isi.isi_valid_pairs,
        isi.isi_violation_rate,
        n,
        rate,
        ptp,
        peak,
        noise_sigma_uv,
        snr,
        abs(peak) / sigma,
        width,
        delay,
        shape,
        sym,
        chance,
        ratio,
        *_acg(t, fs),
        *grade,
    )
