"""两阶段在线 Spike 分选实现、跨块连续检波器、噪声阈值估计与内置可插拔分选器。"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter
from .registry import register_sorter

_MAD_NORM_FACTOR = np.float32(0.67448975)


def estimate_noise_std_uv(samples_uv: np.ndarray, method: str = "mad") -> np.ndarray:
    """估计 1D `(T,)` 或 2D `(C, T)` 高通波形信号的通道级背景噪声标准差（µV）。"""
    arr = np.asarray(samples_uv, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"samples_uv 必须为 1D 或 2D 数组，实际维度为 {arr.ndim}")
    if method not in ("mad", "rms"):
        raise ValueError(f"不支持的噪声估计方法：{method!r}，可选 'mad' 或 'rms'")

    if arr.shape[-1] == 0:
        if arr.ndim == 1:
            return np.asarray(0.0, dtype=np.float32)
        return np.zeros(arr.shape[0], dtype=np.float32)

    if method == "mad":
        med = np.median(arr, axis=-1, keepdims=True)
        mad = np.median(np.abs(arr - med), axis=-1)
        sigma = mad / _MAD_NORM_FACTOR
    else:
        mean = np.mean(arr, axis=-1, keepdims=True)
        sigma = np.sqrt(np.mean((arr - mean) ** 2, axis=-1))
    return np.asarray(sigma, dtype=np.float32)


def estimate_detection_threshold_uv(
    samples_uv: np.ndarray,
    multiplier: float = 4.5,
    method: str = "mad",
    min_abs_threshold_uv: float = 20.0,
) -> np.ndarray:
    """基于 MAD/RMS 背景噪声估计负向 Spike 检波阈值（单位：µV）。"""
    sigma = estimate_noise_std_uv(samples_uv, method=method)
    abs_thr = np.maximum(
        np.float32(multiplier) * sigma,
        np.float32(min_abs_threshold_uv),
    )
    return (-abs_thr).astype(np.float32)


def _shifted_cosine_similarity(wf_a: np.ndarray, wf_b: np.ndarray, max_lag: int = 1) -> float:
    """计算两条模板波形在允许 ±max_lag 采样点对齐平移下的最大余弦相似度。"""
    best = -1.0
    length = min(wf_a.shape[0], wf_b.shape[0])
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            a_seg, b_seg = wf_a[:length], wf_b[:length]
        elif lag > 0:
            a_seg, b_seg = wf_a[lag:length], wf_b[: length - lag]
        else:
            shift = -lag
            a_seg, b_seg = wf_a[: length - shift], wf_b[shift:length]
        if a_seg.size == 0:
            continue
        denom = float(np.linalg.norm(a_seg) * np.linalg.norm(b_seg))
        if denom <= 1e-6:
            continue
        sim = float(np.dot(a_seg, b_seg) / denom)
        if sim > best:
            best = sim
    return best


def merge_similar_clusters(
    labels: np.ndarray,
    waveforms: np.ndarray,
    max_lag: int = 1,
    cosine_threshold: float = 0.95,
    min_amp_ratio: float = 0.80,
) -> np.ndarray:
    """合并同一神经元因 ±1 采样点抖动或轻微幅值漂移而过分裂的子簇。"""
    merged = labels.astype(np.int32, copy=True)
    while True:
        unique_lbls = sorted(set(int(x) for x in merged.tolist()))
        if len(unique_lbls) <= 1:
            break

        means = {
            lbl: np.mean(waveforms[merged == lbl], axis=0).astype(np.float32)
            for lbl in unique_lbls
        }
        norms = {lbl: max(float(np.linalg.norm(wf)), 1e-6) for lbl, wf in means.items()}

        best_pair: tuple[int, int] | None = None
        best_score = -1.0
        for i, lbl_a in enumerate(unique_lbls):
            for lbl_b in unique_lbls[i + 1 :]:
                amp_ratio = min(norms[lbl_a], norms[lbl_b]) / max(norms[lbl_a], norms[lbl_b])
                if amp_ratio < min_amp_ratio:
                    continue
                cos_sim = _shifted_cosine_similarity(
                    means[lbl_a], means[lbl_b], max_lag=max_lag
                )
                if cos_sim >= cosine_threshold and cos_sim > best_score:
                    best_score = cos_sim
                    best_pair = (lbl_a, lbl_b)

        if best_pair is None:
            break
        keep_lbl, drop_lbl = best_pair
        merged[merged == drop_lbl] = keep_lbl

    remap = {old: new for new, old in enumerate(sorted(set(int(x) for x in merged.tolist())))}
    return np.asarray([remap[int(x)] for x in merged.tolist()], dtype=np.int32)


def _select_gmm_labels(
    projected64: np.ndarray,
    waveforms: np.ndarray,
    max_units: int,
    random_state: int = 42,
) -> np.ndarray:
    """带最小簇规模约束的 BIC GMM 聚类，并在聚类后合并同类子簇。"""
    n_samples = waveforms.shape[0]
    min_cluster_size = max(5, int(0.08 * n_samples))
    max_k = min(max_units, max(1, n_samples // max(6, min_cluster_size)))

    best_gmm: GaussianMixture | None = None
    best_bic = float("inf")
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-2,
            random_state=random_state,
        )
        try:
            gmm.fit(projected64)
            cand_labels = gmm.predict(projected64)
            if k > 1:
                _, counts = np.unique(cand_labels, return_counts=True)
                if int(np.min(counts)) < min_cluster_size:
                    continue
            bic = float(gmm.bic(projected64))
        except ValueError:
            continue
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm

    if best_gmm is None:
        return np.zeros(n_samples, dtype=np.int32)

    raw_labels = best_gmm.predict(projected64)
    return merge_similar_clusters(raw_labels, waveforms)


def _build_threshold_array(
    channel_indices: np.ndarray,
    thresholds_uv: dict[int, float] | float,
) -> np.ndarray:
    num_channels = channel_indices.shape[0]
    if isinstance(thresholds_uv, dict):
        # get 不调用 defaultdict 的默认工厂，未列出的通道也要沿用全局值。
        default = -50.0
        if isinstance(thresholds_uv, defaultdict) and thresholds_uv.default_factory is not None:
            default = thresholds_uv.default_factory()
        return np.fromiter(
            (float(thresholds_uv.get(int(ch), default)) for ch in channel_indices.tolist()),
            dtype=np.float32,
            count=num_channels,
        )[:, None]
    return np.full((num_channels, 1), float(thresholds_uv), dtype=np.float32)


def detect_spikes_in_block(
    block: WaveformBlock,
    thresholds_uv: dict[int, float] | float = -50.0,
    pre_samples: int = 20,
    post_samples: int = 40,
    refractory_samples: int = 30,
    peak_search_window: int = 12,
    max_abs_artifact_uv: float | None = None,
) -> list[SpikeSnippet]:
    """无状态单块向量化检波：检测负向过阈值事件并截取峰值对齐的 Spike 片段。"""
    block.validate()
    num_channels, num_samples = block.samples_uv.shape
    snippet_len = pre_samples + post_samples
    if num_channels == 0 or num_samples < snippet_len:
        return []

    max_idx = num_samples - post_samples
    if max_idx <= pre_samples:
        return []

    samples = block.samples_uv
    thr_arr = _build_threshold_array(block.channel_indices, thresholds_uv)

    crossings = (samples[:, pre_samples:max_idx] <= thr_arr) & (
        samples[:, pre_samples - 1 : max_idx - 1] > thr_arr
    )
    row_indices, rel_cols = np.nonzero(crossings)
    if row_indices.size == 0:
        return []

    snippets: list[SpikeSnippet] = []
    search_window = max(1, min(int(peak_search_window), post_samples))
    ch_ids = block.channel_indices
    ts_start = int(block.timestamp_start)
    next_allowed = [pre_samples] * num_channels

    for row_idx, rel_col in zip(row_indices.tolist(), rel_cols.tolist()):
        idx = pre_samples + rel_col
        if idx < next_allowed[row_idx]:
            continue
        local_end = min(max_idx, idx + search_window)
        trace = samples[row_idx]
        peak_idx = idx + int(np.argmin(trace[idx:local_end]))
        start = peak_idx - pre_samples
        end = peak_idx + post_samples
        next_allowed[row_idx] = peak_idx + refractory_samples
        if start < 0 or end > num_samples:
            continue
        wf = trace[start:end].astype(np.float32, copy=True)
        if max_abs_artifact_uv is not None and float(np.max(np.abs(wf))) > max_abs_artifact_uv:
            continue
        snippets.append(
            SpikeSnippet(
                timestamp=ts_start + peak_idx,
                channel_index=int(ch_ids[row_idx]),
                waveform_uv=wf,
                unit_id=0,
            )
        )

    return snippets


class DetectionContext(NamedTuple):
    tail: np.ndarray
    channels: np.ndarray
    end: int
    next_cross: int
    next_allowed: dict[int, int]


class _StreamingBlockDetector:
    """跨块连续 Spike 检波器：通过尾部重叠缓存消除块边界漏检与重复触发。"""

    def __init__(
        self,
        pre_samples: int = 20,
        post_samples: int = 40,
        refractory_samples: int = 30,
        peak_search_window: int = 12,
        max_abs_artifact_uv: float | None = None,
        reject_coincident_artifacts: bool = False,
        coincidence_artifact_ratio: float = 0.5,
        coincidence_min_channels: int = 8,
        coincidence_window_samples: int = 18,
    ) -> None:
        self.pre_samples = int(pre_samples)
        self.post_samples = int(post_samples)
        self.refractory_samples = int(refractory_samples)
        self.peak_search_window = max(1, min(int(peak_search_window), self.post_samples))
        self.max_abs_artifact_uv = max_abs_artifact_uv
        self.reject_coincident_artifacts = bool(reject_coincident_artifacts)
        self.coincidence_artifact_ratio = float(coincidence_artifact_ratio)
        self.coincidence_min_channels = max(2, int(coincidence_min_channels))
        self.coincidence_window_samples = max(0, int(coincidence_window_samples))

        self._tail_len = self.pre_samples + self.post_samples + self.peak_search_window + 1
        self._tail: np.ndarray | None = None
        self._tail_thresholds: np.ndarray | None = None
        self._tail_ts_start: int = 0
        self._tail_end_ts: int = 0
        self._next_cross_ts: int = 0
        self.lookahead: WaveformBlock | None = None
        self._segment_start: int | None = None
        self._channel_indices: np.ndarray | None = None
        self._next_allowed_ts: dict[int, int] = {}
        self.group_winners: dict[int, int] = {}
        self._preview_complete = False
        self._recent_event_ts: list[tuple[int, int]] = []
        self._suppressed_artifact_count: int = 0

    @property
    def suppressed_artifact_count(self) -> int:
        return self._suppressed_artifact_count

    def reset(self) -> None:
        self._tail = None
        self._tail_thresholds = None
        self._tail_ts_start = 0
        self._tail_end_ts = 0
        self._next_cross_ts = 0
        self.lookahead = None
        self._segment_start = None
        self._channel_indices = None
        self._next_allowed_ts.clear()
        self.group_winners.clear()
        self._recent_event_ts.clear()
        self._suppressed_artifact_count = 0

    def _filter_coincident_artifacts(
        self,
        snippets: list[SpikeSnippet],
        num_channels: int,
    ) -> list[SpikeSnippet]:
        """抑制短时间窗内跨多通道同步触发的电刺激/共模伪迹（O(N) 滑窗）。"""
        if (
            not self.reject_coincident_artifacts
            or not snippets
            or num_channels < self.coincidence_min_channels
        ):
            return snippets

        min_hits = max(6, int(math.ceil(self.coincidence_artifact_ratio * num_channels)))
        win = self.coincidence_window_samples
        max_hist_ts = max(s.timestamp for s in snippets)
        recent = [
            (ts, ch)
            for ts, ch in self._recent_event_ts
            if max_hist_ts - ts <= win * 2
        ]

        if len(snippets) + len(recent) < min_hits:
            combined_tail = recent + [(s.timestamp, s.channel_index) for s in snippets]
            combined_tail.sort(key=lambda item: item[0])
            cutoff = max_hist_ts - win
            self._recent_event_ts = [
                item for item in combined_tail if item[0] >= cutoff
            ][-(num_channels * 2) :]
            return snippets

        # 合并只读历史上下文（idx = -1）与当前片段（idx >= 0）
        entries: list[tuple[int, int, int]] = [
            (ts, ch, -1) for ts, ch in recent
        ]
        entries.extend((s.timestamp, s.channel_index, idx) for idx, s in enumerate(snippets))
        entries.sort(key=lambda item: item[0])

        rejected = [False] * len(snippets)
        ch_counts: dict[int, int] = defaultdict(int)
        distinct_ch = 0
        left = 0
        marked_until = -1

        for right, (ts_r, ch_r, _) in enumerate(entries):
            if ch_counts[ch_r] == 0:
                distinct_ch += 1
            ch_counts[ch_r] += 1

            while ts_r - entries[left][0] > win:
                ch_l = entries[left][1]
                ch_counts[ch_l] -= 1
                if ch_counts[ch_l] == 0:
                    distinct_ch -= 1
                left += 1

            if distinct_ch >= min_hits:
                mark_start = max(left, marked_until + 1)
                for pos in range(mark_start, right + 1):
                    snip_idx = entries[pos][2]
                    if snip_idx >= 0:
                        rejected[snip_idx] = True
                marked_until = right

        cutoff = max_hist_ts - win
        self._recent_event_ts = [
            (ts, ch) for ts, ch, _ in entries if ts >= cutoff
        ][-(num_channels * 2) :]

        kept = [snip for idx, snip in enumerate(snippets) if not rejected[idx]]
        self._suppressed_artifact_count += len(snippets) - len(kept)
        return kept

    def process_block(
        self,
        block: WaveformBlock,
        thresholds_uv: dict[int, float] | float = -50.0,
    ) -> tuple[list[SpikeSnippet], np.ndarray, int]:
        """处理单个连续数据块，返回 `(检出片段, 拼接波形矩阵, 拼接起始时间戳)`。"""
        block.validate()
        num_channels, block_len = block.samples_uv.shape
        if num_channels == 0 or block_len == 0:
            return [], block.samples_uv, int(block.timestamp_start)

        is_contiguous = (
            self._tail is not None
            and self._channel_indices is not None
            and int(block.timestamp_start) == self._tail_end_ts
            and np.array_equal(block.channel_indices, self._channel_indices)
        )

        if is_contiguous:
            assert self._tail is not None
            combined = np.concatenate([self._tail, block.samples_uv], axis=1)
            combined_ts_start = self._tail_ts_start
            min_cross_idx = max(self.pre_samples, self._next_cross_ts - combined_ts_start)
            if self._segment_start is not None and combined_ts_start >= self._segment_start:
                self._segment_start = None
        else:
            self._next_allowed_ts.clear()
            self.group_winners.clear()
            self._segment_start = None
            combined = block.samples_uv
            combined_ts_start = int(block.timestamp_start)
            min_cross_idx = self.pre_samples

        # 仅借下一批真实的峰后窗。预读部分不计入本块长度，不重复提交。
        data_len = combined.shape[1]
        following, self.lookahead = self.lookahead, None
        if (
            following is not None
            and following.timestamp_start == combined_ts_start + data_len
            and np.array_equal(block.channel_indices, following.channel_indices)
        ):
            after = following.samples_uv[:, : self.post_samples - 1]
            combined = np.concatenate([combined, after], axis=1)
        comb_len = combined.shape[1]
        self._preview_complete = comb_len - data_len == self.post_samples - 1
        safe_cross_end = max(
            min_cross_idx,
            comb_len - self.post_samples + 1,
        )

        # 搜索窗不长于峰后窗。先找真实谷底，仅把峰后样点仍不足的越线留到下块。
        next_cross = safe_cross_end
        snippets: list[SpikeSnippet] = []
        # 尾部未凑齐峰后窗的样点沿用它们当时的阈值，不追溯应用下一秒的噪声估计。
        current = _build_threshold_array(block.channel_indices, thresholds_uv)
        limits = np.broadcast_to(current, (num_channels, data_len))
        if is_contiguous and self._tail_thresholds is not None:
            limits = np.hstack((self._tail_thresholds, limits[:, -block_len:]))
        if safe_cross_end > min_cross_idx and comb_len >= self.pre_samples + self.post_samples:
            thr_arr = limits[:, min_cross_idx:safe_cross_end]
            crossings = (combined[:, min_cross_idx:safe_cross_end] <= thr_arr) & (
                combined[:, min_cross_idx - 1 : safe_cross_end - 1] > thr_arr
            )
            row_indices, rel_cols = np.nonzero(crossings)
            if row_indices.size > 0:
                ch_ids = block.channel_indices
                for row_idx, rel_col in zip(row_indices.tolist(), rel_cols.tolist()):
                    idx = min_cross_idx + rel_col
                    cross_ts = combined_ts_start + idx
                    ch_idx = int(ch_ids[row_idx])
                    if cross_ts < self._next_allowed_ts.get(ch_idx, combined_ts_start):
                        continue

                    trace = combined[row_idx]
                    local_end = idx + self.peak_search_window
                    peak_idx = idx + int(np.argmin(trace[idx:local_end]))
                    if peak_idx + self.post_samples > comb_len:
                        next_cross = min(next_cross, idx)
                        continue
                    peak_ts = combined_ts_start + peak_idx
                    if self._segment_start is not None and peak_ts < self._segment_start:
                        continue
                    self._next_allowed_ts[ch_idx] = peak_ts + self.refractory_samples

                    start = peak_idx - self.pre_samples
                    end = peak_idx + self.post_samples
                    if start < 0 or end > comb_len:
                        continue
                    wf = trace[start:end].astype(np.float32, copy=True)
                    if (
                        self.max_abs_artifact_uv is not None
                        and float(np.max(np.abs(wf))) > self.max_abs_artifact_uv
                    ):
                        continue
                    snippets.append(
                        SpikeSnippet(
                            timestamp=peak_ts,
                            channel_index=ch_idx,
                            waveform_uv=wf,
                            unit_id=0,
                        )
                    )

        keep_len = min(data_len, self._tail_len)
        self._tail = combined[:, data_len - keep_len : data_len].copy()
        self._tail_thresholds = limits[:, -keep_len:].copy()
        self._tail_ts_start = combined_ts_start + (data_len - keep_len)
        self._tail_end_ts = combined_ts_start + data_len
        self._next_cross_ts = combined_ts_start + next_cross
        self._channel_indices = block.channel_indices.copy()

        snippets = self._filter_coincident_artifacts(snippets, num_channels)
        return snippets, combined, combined_ts_start


def set_lookahead(sorter: BaseSpikeSorter, following: WaveformBlock | None) -> None:
    """Allow a built-in detector to finish complete troughs before a possible cut."""
    detector = getattr(sorter, "_detector", None)
    if isinstance(detector, _StreamingBlockDetector):
        detector.lookahead = following


def discard_incomplete_crossings(sorter: BaseSpikeSorter) -> list[tuple[int, int]]:
    """Retire eligible crossings lacking post-trigger samples at an epoch cut."""
    d = getattr(sorter, "_detector", None)
    if not isinstance(d, _StreamingBlockDetector) or d._tail is None or d._preview_complete:
        # 借足后窗仍待处理的越线，其谷底在下一包，交给新段。
        return []
    if d._tail_thresholds is None or d._channel_indices is None:
        return []
    left = max(1, d._next_cross_ts - d._tail_ts_start)
    if left >= d._tail.shape[1]:
        return []
    limits = d._tail_thresholds[:, left:]
    rows, cols = np.nonzero(
        (d._tail[:, left:] <= limits) & (d._tail[:, left - 1:-1] > limits)
    )
    result = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        ch = int(d._channel_indices[row])
        sample = d._tail_ts_start + left + col
        if sample >= d._next_allowed_ts.get(ch, d._tail_ts_start):
            result.append((ch, sample))
    # 保留触发前的电压。已经列为放弃的越线不在新段重复判断。
    d._next_cross_ts = d._tail_end_ts
    return result


def detection_context(sorter: BaseSpikeSorter) -> DetectionContext | None:
    """Keep voltage context and refractory times, never labels or a fitted model."""
    d = getattr(sorter, "_detector", None)
    if not isinstance(d, _StreamingBlockDetector) or d._tail is None:
        return None
    return DetectionContext(
        d._tail, d._channel_indices, d._tail_end_ts, d._next_cross_ts, d._next_allowed_ts.copy()
    )


def begin_segment(sorter: BaseSpikeSorter, context: DetectionContext | None = None) -> None:
    """Continue the signal across a model change without emitting earlier troughs."""
    d = getattr(sorter, "_detector", None)
    if not isinstance(d, _StreamingBlockDetector):
        return
    d.reset()
    if context is not None:
        d._tail = context.tail
        d._tail_ts_start = context.end - context.tail.shape[1]
        d._tail_end_ts = d._segment_start = context.end
        d._next_cross_ts = context.next_cross
        d._channel_indices = context.channels
        d._next_allowed_ts = context.next_allowed


def compute_isi_violation_rate(
    timestamps: np.ndarray,
    sample_rate_hz: float,
    refractory_ms: float = 1.5,
) -> float:
    """计算脉冲间隔（ISI）小于绝对不应期的比例，用于评估单单元纯度。"""
    if timestamps.size < 2:
        return 0.0
    sorted_ts = np.sort(timestamps)
    isis_ms = np.diff(sorted_ts) * (1000.0 / sample_rate_hz)
    violations = int(np.sum(isis_ms < refractory_ms))
    return float(violations / isis_ms.size)


class ChannelOnlineSorter:
    """单通道两阶段分选器：校准期用 PCA + 指定聚类策略建模板，在线期纯 NumPy 匹配。"""

    def __init__(
        self,
        channel_index: int,
        n_components: int = 3,
        sample_rate_hz: float = 30000.0,
        rejection_sigma: float = 4.0,
        min_rejection_distance: float = 25.0,
        cluster_method: str = "gmm",
        algorithm_name: str = "pca_gmm_online",
    ) -> None:
        self.channel_index = channel_index
        self.n_components = n_components
        self.sample_rate_hz = sample_rate_hz
        self.rejection_sigma = float(rejection_sigma)
        self.min_rejection_distance = float(min_rejection_distance)
        self.cluster_method = cluster_method
        self.algorithm_name = algorithm_name

        self._pca_mean: np.ndarray | None = None
        self._pca_components_T: np.ndarray | None = None
        self._templates: list[UnitTemplate] = []
        self._feature_centers: np.ndarray | None = None
        self._center_sq_norms: np.ndarray | None = None
        self._max_distances: np.ndarray | None = None
        self._unit_ids: np.ndarray | None = None

    @property
    def is_calibrated(self) -> bool:
        return (
            self._pca_mean is not None
            and self._pca_components_T is not None
            and len(self._templates) > 0
        )

    @property
    def templates(self) -> list[UnitTemplate]:
        return list(self._templates)

    def fit_calibration(
        self,
        snippets: Sequence[SpikeSnippet],
        max_units: int = 4,
        min_spikes: int = 12,
        random_state: int = 42,
        noise_std_uv: float | None = None,
        rejection_sigma: float | None = None,
        min_rejection_distance: float | None = None,
    ) -> list[UnitTemplate]:
        """利用校准期片段拟合 PCA + 聚类策略，合并过分裂子簇并锁定模板与拒识半径。"""
        from .clustering import select_cluster_labels

        if len(snippets) < min_spikes:
            raise ValueError(
                f"通道 {self.channel_index} 至少需要 {min_spikes} 个 Spike 才能校准，"
                f"当前仅收集到 {len(snippets)} 个"
            )

        rej_sigma = self.rejection_sigma if rejection_sigma is None else float(rejection_sigma)
        min_rej = (
            self.min_rejection_distance
            if min_rejection_distance is None
            else float(min_rejection_distance)
        )

        waveforms = np.vstack([s.waveform_uv for s in snippets]).astype(np.float32)
        n_samples, n_features = waveforms.shape
        n_comp = min(self.n_components, n_samples, n_features)
        pca = PCA(n_components=n_comp, random_state=random_state)
        projected64 = pca.fit_transform(waveforms).astype(np.float64)
        projected = projected64.astype(np.float32)

        labels = select_cluster_labels(
            self.cluster_method,
            projected64,
            waveforms,
            max_units=max_units,
            random_state=random_state,
        )

        unique_labels = sorted(set(int(lbl) for lbl in labels))
        templates: list[UnitTemplate] = []
        centers: list[np.ndarray] = []
        max_dists: list[float] = []
        unit_ids: list[int] = []

        all_ts = np.asarray([s.timestamp for s in snippets], dtype=np.int64)
        ts_span = int(np.max(all_ts) - np.min(all_ts))
        duration_s = max(1e-3, float(ts_span) / self.sample_rate_hz)

        if noise_std_uv is None:
            baseline_slice = waveforms[:, : min(8, n_features)].reshape(-1)
            est_noise = float(estimate_noise_std_uv(baseline_slice, method="mad"))
        else:
            est_noise = float(noise_std_uv)
        est_noise = max(est_noise, 1e-3)

        for new_uid, raw_lbl in enumerate(unique_labels, start=1):
            mask = labels == raw_lbl
            cluster_wfs = waveforms[mask]
            cluster_proj = projected[mask]
            cluster_ts = all_ts[mask]

            center = np.mean(cluster_proj, axis=0).astype(np.float32)
            dists = np.linalg.norm(cluster_proj - center, axis=1)
            med_d = float(np.median(dists))
            mad_d = float(1.4826 * np.median(np.abs(dists - med_d)))
            mean_wf = np.mean(cluster_wfs, axis=0).astype(np.float32)
            scale_floor = max(min_rej, 0.22 * float(np.linalg.norm(mean_wf)))
            max_dist = max(med_d + rej_sigma * max(mad_d, 1e-3), scale_floor)

            isi_viol = compute_isi_violation_rate(cluster_ts, self.sample_rate_hz)
            snr = abs(float(np.min(mean_wf))) / est_noise

            templates.append(
                UnitTemplate(
                    channel_index=self.channel_index,
                    unit_id=new_uid,
                    mean_waveform_uv=mean_wf,
                    feature_center=center,
                    max_distance=max_dist,
                    firing_rate_hz=float(np.sum(mask)) / duration_s,
                    extra={
                        "algorithm": self.algorithm_name,
                        "cluster_method": self.cluster_method,
                        "n_calib_spikes": int(np.sum(mask)),
                        "isi_violation_rate": isi_viol,
                        "rejection_distance": max_dist,
                        "noise_std_uv": est_noise,
                        "snr": snr,
                    },
                )
            )
            centers.append(center)
            max_dists.append(max_dist)
            unit_ids.append(new_uid)

        self._pca_mean = pca.mean_.astype(np.float32)
        self._pca_components_T = pca.components_.T.astype(np.float32)
        self._templates = templates
        self._feature_centers = np.vstack(centers).astype(np.float32)
        self._center_sq_norms = np.sum(self._feature_centers ** 2, axis=1).astype(np.float32)
        self._max_distances = np.asarray(max_dists, dtype=np.float32)
        self._unit_ids = np.asarray(unit_ids, dtype=np.int32)
        return self.templates

    def predict_batch(self, snippets: Sequence[SpikeSnippet]) -> list[SpikeSnippet]:
        """使用纯 NumPy BLAS 投影与模板最近邻距离，批量打上 unit_id 与通用特征坐标。"""
        if not snippets:
            return []
        if not self.is_calibrated:
            return [
                SpikeSnippet(
                    timestamp=s.timestamp,
                    channel_index=s.channel_index,
                    waveform_uv=s.waveform_uv,
                    unit_id=0,
                    feature_coords=s.feature_coords,
                )
                for s in snippets
            ]

        assert self._pca_mean is not None
        assert self._pca_components_T is not None
        assert self._feature_centers is not None
        assert self._center_sq_norms is not None
        assert self._max_distances is not None
        assert self._unit_ids is not None

        waveforms = np.vstack([s.waveform_uv for s in snippets]).astype(np.float32)
        projected = ((waveforms - self._pca_mean) @ self._pca_components_T).astype(np.float32)
        proj_sq = np.sum(projected * projected, axis=1, keepdims=True)
        sq_dists = proj_sq + self._center_sq_norms[None, :] - 2.0 * (
            projected @ self._feature_centers.T
        )
        nearest_idx = np.argmin(sq_dists, axis=1)
        row_ids = np.arange(len(snippets))
        nearest_dist = np.sqrt(np.maximum(sq_dists[row_ids, nearest_idx], np.float32(0.0)))
        accepted = nearest_dist <= self._max_distances[nearest_idx]

        assigned: list[SpikeSnippet] = []
        for idx, snippet in enumerate(snippets):
            uid = int(self._unit_ids[nearest_idx[idx]]) if accepted[idx] else 0
            assigned.append(
                SpikeSnippet(
                    timestamp=snippet.timestamp,
                    channel_index=snippet.channel_index,
                    waveform_uv=snippet.waveform_uv,
                    unit_id=uid,
                    feature_coords=projected[idx].astype(np.float32, copy=True),
                )
            )
        return assigned


@register_sorter
class PCAGMMOnlineSorter(BaseSpikeSorter):
    """内置默认分选器：跨块连续检波 + PCA 投影 + GMM/K-means/贝叶斯 EM 聚类建模板。"""

    name = "pca_gmm_online"
    display_name = "PCA + GMM"
    supports_multichannel = False

    def __init__(
        self,
        n_components: int = 3,
        max_units_per_channel: int = 4,
        max_units: int | None = None,
        cluster_method: str = "gmm",
        min_calib_spikes: int = 12,
        auto_threshold_mode: str = "manual",
        threshold_multiplier: float = 4.5,
        min_abs_threshold_uv: float = 20.0,
        pre_samples: int = 20,
        post_samples: int = 40,
        refractory_ms: float = 1.0,
        peak_search_window: int = 12,
        rejection_sigma: float = 4.0,
        min_rejection_distance: float = 25.0,
        max_abs_artifact_uv: float | None = None,
        reject_coincident_artifacts: bool = True,
        coincidence_artifact_ratio: float = 0.5,
        coincidence_min_channels: int = 8,
        coincidence_window_ms: float = 0.3,
    ) -> None:
        if auto_threshold_mode not in ("manual", "mad", "rms"):
            raise ValueError(
                f"不支持的 auto_threshold_mode：{auto_threshold_mode!r}，可选 'manual'/'mad'/'rms'"
            )
        self._cluster_method = cluster_method
        self._n_components = n_components
        self._max_units_per_channel = int(
            max_units if max_units is not None else max_units_per_channel
        )
        self._min_calib_spikes = min_calib_spikes
        self._auto_threshold_mode = auto_threshold_mode
        self._threshold_multiplier = float(threshold_multiplier)
        self._min_abs_threshold_uv = float(min_abs_threshold_uv)
        self._pre_samples = int(pre_samples)
        self._post_samples = int(post_samples)
        self._refractory_ms = float(refractory_ms)
        self._peak_search_window = int(peak_search_window)
        self._rejection_sigma = float(rejection_sigma)
        self._min_rejection_distance = float(min_rejection_distance)
        self._max_abs_artifact_uv = max_abs_artifact_uv
        self._reject_coincident_artifacts = bool(reject_coincident_artifacts)
        self._coincidence_artifact_ratio = float(coincidence_artifact_ratio)
        self._coincidence_min_channels = int(coincidence_min_channels)
        self._coincidence_window_ms = float(coincidence_window_ms)

        self._sample_rate_hz: float = 30000.0
        self._thresholds_uv: dict[int, float] | float = -50.0
        self._probe_geometry: ProbeGeometry | None = None
        self._sorters: dict[int, ChannelOnlineSorter] = {}
        self._detector = self._make_detector()

    @property
    def is_calibrated(self) -> bool:
        return any(sorter.is_calibrated for sorter in self._sorters.values())

    @property
    def thresholds_uv(self) -> dict[int, float] | float:
        if isinstance(self._thresholds_uv, dict):
            return dict(self._thresholds_uv)
        return self._thresholds_uv

    @property
    def suppressed_artifact_count(self) -> int:
        return self._detector.suppressed_artifact_count

    def set_coincident_artifact_rejection(self, enabled: bool) -> None:
        self._reject_coincident_artifacts = bool(enabled)
        self._detector.reject_coincident_artifacts = self._reject_coincident_artifacts

    def _refractory_samples(self) -> int:
        return max(1, int(round(self._refractory_ms * self._sample_rate_hz / 1000.0)))

    def _coincidence_window_samples(self) -> int:
        return max(2, int(round(2.0 * self._coincidence_window_ms * self._sample_rate_hz / 1000.0)))

    def _make_detector(self) -> _StreamingBlockDetector:
        return _StreamingBlockDetector(
            pre_samples=self._pre_samples,
            post_samples=self._post_samples,
            refractory_samples=self._refractory_samples(),
            peak_search_window=self._peak_search_window,
            max_abs_artifact_uv=self._max_abs_artifact_uv,
            reject_coincident_artifacts=self._reject_coincident_artifacts,
            coincidence_artifact_ratio=self._coincidence_artifact_ratio,
            coincidence_min_channels=self._coincidence_min_channels,
            coincidence_window_samples=self._coincidence_window_samples(),
        )

    def configure(
        self,
        sample_rate_hz: float,
        thresholds_uv: dict[int, float] | float = -50.0,
        probe_geometry: ProbeGeometry | None = None,
    ) -> None:
        self._sample_rate_hz = float(sample_rate_hz)
        self._thresholds_uv = (
            dict(thresholds_uv) if isinstance(thresholds_uv, dict) else float(thresholds_uv)
        )
        if probe_geometry is not None:
            probe_geometry.validate()
        self._probe_geometry = probe_geometry
        self._detector = self._make_detector()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if isinstance(self._thresholds_uv, float):
            default_thr = self._thresholds_uv
            self._thresholds_uv = defaultdict(lambda: default_thr)
        self._thresholds_uv[channel_index] = float(threshold_uv)

    def _estimate_channel_noise(self, blocks: Sequence[WaveformBlock]) -> dict[int, float]:
        per_ch_samples: dict[int, list[np.ndarray]] = defaultdict(list)
        for block in blocks:
            block.validate()
            for row_idx, ch_raw in enumerate(block.channel_indices):
                per_ch_samples[int(ch_raw)].append(block.samples_uv[row_idx])

        noise_method = "rms" if self._auto_threshold_mode == "rms" else "mad"
        per_ch_noise: dict[int, float] = {}
        for ch_idx, chunks in per_ch_samples.items():
            concat = np.concatenate(chunks)
            per_ch_noise[ch_idx] = float(estimate_noise_std_uv(concat, method=noise_method))
        return per_ch_noise

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        per_ch_noise = self._estimate_channel_noise(blocks)
        if self._auto_threshold_mode in ("mad", "rms"):
            for ch_idx, sigma in per_ch_noise.items():
                auto_thr = -max(self._threshold_multiplier * sigma, self._min_abs_threshold_uv)
                self.set_channel_threshold(ch_idx, auto_thr)

        calib_detector = self._make_detector()
        per_ch: dict[int, list[SpikeSnippet]] = defaultdict(list)
        for block in blocks:
            snips, _, _ = calib_detector.process_block(block, thresholds_uv=self._thresholds_uv)
            for snip in snips:
                per_ch[snip.channel_index].append(snip)

        self._sorters.clear()
        self._detector.reset()
        all_templates: list[UnitTemplate] = []
        for ch_idx, snips in sorted(per_ch.items()):
            if len(snips) >= self._min_calib_spikes:
                ch_sorter = ChannelOnlineSorter(
                    channel_index=ch_idx,
                    n_components=self._n_components,
                    sample_rate_hz=self._sample_rate_hz,
                    rejection_sigma=self._rejection_sigma,
                    min_rejection_distance=self._min_rejection_distance,
                    cluster_method=self._cluster_method,
                    algorithm_name=self.name,
                )
                templates = ch_sorter.fit_calibration(
                    snips,
                    max_units=self._max_units_per_channel,
                    min_spikes=self._min_calib_spikes,
                    noise_std_uv=per_ch_noise.get(ch_idx),
                )
                self._sorters[ch_idx] = ch_sorter
                all_templates.extend(templates)
        return all_templates

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        raw_snippets, _, _ = self._detector.process_block(
            block, thresholds_uv=self._thresholds_uv
        )
        if not raw_snippets:
            return []

        per_ch: dict[int, list[SpikeSnippet]] = defaultdict(list)
        for snip in raw_snippets:
            per_ch[snip.channel_index].append(snip)

        results: list[SpikeSnippet] = []
        for ch_idx, snips in per_ch.items():
            ch_sorter = self._sorters.get(ch_idx)
            if ch_sorter is not None and ch_sorter.is_calibrated:
                results.extend(ch_sorter.predict_batch(snips))
            else:
                results.extend(snips)
        results.sort(key=lambda s: (s.timestamp, s.channel_index))
        return results

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        if channel_index is not None:
            sorter = self._sorters.get(channel_index)
            return sorter.templates if sorter is not None else []
        templates: list[UnitTemplate] = []
        for ch_idx in sorted(self._sorters):
            templates.extend(self._sorters[ch_idx].templates)
        return templates

    def reset(self) -> None:
        self._sorters.clear()
        self._detector.reset()


@register_sorter
class PCAKMeansOnlineSorter(PCAGMMOnlineSorter):
    """单通道 PCA + K-means 分选（K 在 1…最大聚类数之间按轮廓系数自动选择）。"""

    name = "pca_kmeans"
    display_name = "PCA + K-means"
    supports_multichannel = False

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("cluster_method", "kmeans")
        super().__init__(**kwargs)


@register_sorter
class PCABayesOnlineSorter(PCAGMMOnlineSorter):
    """单通道 PCA + 贝叶斯 EM（Dirichlet 过程变分贝叶斯 GMM）分选。"""

    name = "pca_bayes"
    display_name = "PCA + Bayesian EM"
    supports_multichannel = False

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("cluster_method", "bayes")
        super().__init__(**kwargs)


class ThresholdOnlySorter(BaseSpikeSorter):
    """仅阈值检波、不做聚类的对照分选器（所有事件 unit_id=0）。"""

    name = "threshold_only"
    display_name = "仅阈值检波（对照）"
    supports_multichannel = False

    def __init__(self) -> None:
        self._sample_rate_hz: float = 30000.0
        self._thresholds_uv: dict[int, float] | float = -50.0
        self._calibrated = False
        self._detector = _StreamingBlockDetector()

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def configure(
        self,
        sample_rate_hz: float,
        thresholds_uv: dict[int, float] | float = -50.0,
        probe_geometry: ProbeGeometry | None = None,
    ) -> None:
        self._sample_rate_hz = float(sample_rate_hz)
        self._thresholds_uv = (
            dict(thresholds_uv) if isinstance(thresholds_uv, dict) else float(thresholds_uv)
        )
        if probe_geometry is not None:
            probe_geometry.validate()
        self._detector = _StreamingBlockDetector(
            refractory_samples=max(1, int(round(self._sample_rate_hz / 1000.0)))
        )

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if isinstance(self._thresholds_uv, float):
            default_thr = self._thresholds_uv
            self._thresholds_uv = defaultdict(lambda: default_thr)
        self._thresholds_uv[channel_index] = float(threshold_uv)

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        self._calibrated = True
        self._detector.reset()
        return []

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        snippets, _, _ = self._detector.process_block(block, thresholds_uv=self._thresholds_uv)
        return snippets

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        return []

    def reset(self) -> None:
        self._calibrated = False
        self._detector.reset()
