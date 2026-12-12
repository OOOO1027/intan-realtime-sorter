"""混合模板匹配分选插件：使用内置 SVD/GMM 或注入外部模板，在线执行向量化匹配。"""

from __future__ import annotations

import importlib.util
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter
from .online_sorter import (
    _select_gmm_labels,
    _StreamingBlockDetector,
    compute_isi_violation_rate,
    estimate_noise_std_uv,
)
from .registry import register_sorter

ExternalCalibratorFn = Callable[
    [Sequence[WaveformBlock], float, dict[int, float] | float],
    list[UnitTemplate],
]


def is_spikeinterface_available() -> bool:
    """检查当前环境是否安装了可选依赖 spikeinterface。"""
    return importlib.util.find_spec("spikeinterface") is not None


def _compute_core_window(mean_waveforms: np.ndarray, sample_rate_hz: float) -> tuple[int, int]:
    """计算围绕动作电位主负峰的 ±0.5 ms 核心窗口，避免长尾背景噪声拉低余弦相似度。"""
    n_samples = int(mean_waveforms.shape[1])
    if n_samples <= 0:
        return 0, 0
    trough_idx = int(np.median(np.argmin(mean_waveforms, axis=1)))
    half_w = max(6, int(round(0.0005 * float(sample_rate_hz))))
    core_start = max(0, trough_idx - half_w)
    core_end = min(n_samples, trough_idx + half_w + 1)
    if core_end <= core_start:
        return 0, n_samples
    return core_start, core_end


class _ChannelTemplateMatcher:
    """单通道 SVD 特征投影 + L2/余弦相似度混合模板匹配器。"""

    def __init__(
        self,
        channel_index: int,
        sample_rate_hz: float = 30000.0,
        n_components: int = 3,
        min_cosine_similarity: float = 0.72,
        rejection_sigma: float = 4.0,
        min_rejection_distance: float = 18.0,
    ) -> None:
        self.channel_index = channel_index
        self.sample_rate_hz = float(sample_rate_hz)
        self.n_components = int(n_components)
        self.min_cosine_similarity = float(min_cosine_similarity)
        self.rejection_sigma = float(rejection_sigma)
        self.min_rejection_distance = float(min_rejection_distance)

        self._templates: list[UnitTemplate] = []
        self._basis_mean: np.ndarray | None = None
        self._basis_T: np.ndarray | None = None
        self._mean_waveforms: np.ndarray | None = None  # (K, W)
        self._mean_sq_norms: np.ndarray | None = None  # (K,)
        self._core_norm_waveforms: np.ndarray | None = None  # (K, W_core)
        self._core_start: int = 0
        self._core_end: int = 0
        self._min_cosines: np.ndarray | None = None  # (K,)
        self._max_distances: np.ndarray | None = None  # (K,)
        self._unit_ids: np.ndarray | None = None  # (K,)

    @property
    def is_ready(self) -> bool:
        return (
            self._mean_waveforms is not None
            and self._basis_mean is not None
            and self._basis_T is not None
            and len(self._templates) > 0
        )

    @property
    def templates(self) -> list[UnitTemplate]:
        return list(self._templates)

    def fit_builtin_svd(
        self,
        snippets: Sequence[SpikeSnippet],
        max_units: int = 4,
        min_spikes: int = 12,
        noise_std_uv: float = 8.0,
        backend_name: str = "builtin_svd_fallback",
        random_state: int = 42,
    ) -> list[UnitTemplate]:
        if len(snippets) < min_spikes:
            return []

        waveforms = np.vstack([s.waveform_uv for s in snippets]).astype(np.float32)
        n_samples, n_features = waveforms.shape
        basis_mean = np.mean(waveforms, axis=0).astype(np.float32)
        centered = waveforms - basis_mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        n_comp = min(self.n_components, n_samples, n_features, vt.shape[0])
        basis_T = vt[:n_comp].T.astype(np.float32)
        projected64 = (centered @ basis_T).astype(np.float64)
        projected = projected64.astype(np.float32)

        labels = _select_gmm_labels(
            projected64, waveforms, max_units=max_units, random_state=random_state
        )

        all_ts = np.asarray([s.timestamp for s in snippets], dtype=np.int64)
        ts_span = int(np.max(all_ts) - np.min(all_ts))
        duration_s = max(1e-3, float(ts_span) / self.sample_rate_hz)

        unique_labels = sorted(set(int(x) for x in labels))
        raw_means = np.vstack(
            [np.mean(waveforms[labels == lbl], axis=0) for lbl in unique_labels]
        ).astype(np.float32)
        core_start, core_end = _compute_core_window(raw_means, self.sample_rate_hz)

        templates: list[UnitTemplate] = []
        for new_uid, raw_lbl in enumerate(unique_labels, start=1):
            mask = labels == raw_lbl
            cluster_wfs = waveforms[mask]
            cluster_proj = projected[mask]
            cluster_ts = all_ts[mask]

            mean_wf = np.mean(cluster_wfs, axis=0).astype(np.float32)
            l2_dists = np.linalg.norm(cluster_wfs - mean_wf, axis=1)
            med_d = float(np.median(l2_dists))
            mad_d = float(1.4826 * np.median(np.abs(l2_dists - med_d)))
            scale_floor = max(
                self.min_rejection_distance, 0.25 * float(np.linalg.norm(mean_wf))
            )
            max_dist = max(med_d + self.rejection_sigma * max(mad_d, 1e-3), scale_floor)

            # 在主峰核心窗内计算类内余弦下限，避免低信噪比条件下全窗背景噪声导致误拒识
            core_tpl = mean_wf[core_start:core_end]
            core_tpl_norm = core_tpl / max(float(np.linalg.norm(core_tpl)), 1e-6)
            core_cluster = cluster_wfs[:, core_start:core_end]
            c_norms = np.maximum(
                np.linalg.norm(core_cluster, axis=1, keepdims=True), np.float32(1e-6)
            )
            cluster_cos = (core_cluster / c_norms) @ core_tpl_norm
            unit_min_cos = max(
                0.35, min(self.min_cosine_similarity, float(np.percentile(cluster_cos, 5)) - 0.12)
            )

            center = np.mean(cluster_proj, axis=0).astype(np.float32)
            isi_viol = compute_isi_violation_rate(cluster_ts, self.sample_rate_hz)
            snr = abs(float(np.min(mean_wf))) / max(float(noise_std_uv), 1e-3)

            templates.append(
                UnitTemplate(
                    channel_index=self.channel_index,
                    unit_id=new_uid,
                    mean_waveform_uv=mean_wf,
                    feature_center=center,
                    max_distance=max_dist,
                    firing_rate_hz=float(np.sum(mask)) / duration_s,
                    extra={
                        "algorithm": "spikeinterface_hybrid",
                        "calibration_backend": backend_name,
                        "spikeinterface_available": is_spikeinterface_available(),
                        "n_calib_spikes": int(np.sum(mask)),
                        "isi_violation_rate": isi_viol,
                        "min_cosine_similarity": float(unit_min_cos),
                        "snr": snr,
                    },
                )
            )

        self.load_templates(templates, basis_mean=basis_mean, basis_T=basis_T)
        return self.templates

    def load_templates(
        self,
        templates: Sequence[UnitTemplate],
        basis_mean: np.ndarray | None = None,
        basis_T: np.ndarray | None = None,
    ) -> None:
        if not templates:
            self._templates = []
            self._mean_waveforms = None
            return

        sorted_tpls = sorted(templates, key=lambda t: t.unit_id)
        mean_wfs = np.vstack([t.mean_waveform_uv for t in sorted_tpls]).astype(np.float32)
        n_tpl, n_samples = mean_wfs.shape

        if basis_mean is None or basis_T is None:
            b_mean = np.mean(mean_wfs, axis=0).astype(np.float32)
            centered = mean_wfs - b_mean
            if n_tpl >= 2:
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                n_comp = min(self.n_components, vt.shape[0], n_samples)
                b_T = vt[:n_comp].T.astype(np.float32)
            else:
                b_T = np.eye(n_samples, min(self.n_components, n_samples), dtype=np.float32)
        else:
            b_mean = np.asarray(basis_mean, dtype=np.float32)
            b_T = np.asarray(basis_T, dtype=np.float32)

        core_start, core_end = _compute_core_window(mean_wfs, self.sample_rate_hz)
        core_wfs = mean_wfs[:, core_start:core_end]
        core_norms = np.maximum(
            np.linalg.norm(core_wfs, axis=1, keepdims=True), np.float32(1e-6)
        )

        enriched: list[UnitTemplate] = []
        max_dists: list[float] = []
        min_cosines: list[float] = []
        unit_ids: list[int] = []
        default_cos = min(self.min_cosine_similarity, 0.55)
        for tpl in sorted_tpls:
            max_d = float(tpl.max_distance)
            if max_d <= 0.0:
                max_d = max(
                    self.min_rejection_distance,
                    0.35 * float(np.linalg.norm(tpl.mean_waveform_uv)),
                )
            center = tpl.feature_center
            if center is None:
                center = ((tpl.mean_waveform_uv.astype(np.float32) - b_mean) @ b_T).astype(
                    np.float32
                )
            extra = dict(tpl.extra)
            extra.setdefault("algorithm", "spikeinterface_hybrid")
            extra.setdefault("calibration_backend", "external_templates")
            enriched.append(
                UnitTemplate(
                    channel_index=tpl.channel_index,
                    unit_id=tpl.unit_id,
                    mean_waveform_uv=tpl.mean_waveform_uv.astype(np.float32, copy=True),
                    feature_center=center,
                    max_distance=max_d,
                    firing_rate_hz=tpl.firing_rate_hz,
                    extra=extra,
                )
            )
            max_dists.append(max_d)
            min_cosines.append(float(extra.get("min_cosine_similarity", default_cos)))
            unit_ids.append(tpl.unit_id)

        self._templates = enriched
        self._basis_mean = b_mean
        self._basis_T = b_T
        self._mean_waveforms = mean_wfs
        self._mean_sq_norms = np.sum(mean_wfs * mean_wfs, axis=1).astype(np.float32)
        self._core_start = core_start
        self._core_end = core_end
        self._core_norm_waveforms = (core_wfs / core_norms).astype(np.float32)
        self._min_cosines = np.asarray(min_cosines, dtype=np.float32)
        self._max_distances = np.asarray(max_dists, dtype=np.float32)
        self._unit_ids = np.asarray(unit_ids, dtype=np.int32)

    def match_batch(self, snippets: Sequence[SpikeSnippet]) -> list[SpikeSnippet]:
        if not snippets:
            return []
        if not self.is_ready:
            return list(snippets)

        assert self._basis_mean is not None
        assert self._basis_T is not None
        assert self._mean_waveforms is not None
        assert self._mean_sq_norms is not None
        assert self._core_norm_waveforms is not None
        assert self._min_cosines is not None
        assert self._max_distances is not None
        assert self._unit_ids is not None

        if len(snippets) == 1:
            # 在线短块通常每通道只有一个事件，避免堆叠、行索引和整批归一化分配。
            snip = snippets[0]
            wf = snip.waveform_uv
            dist_sq = (wf @ wf) + self._mean_sq_norms - 2.0 * (self._mean_waveforms @ wf)
            nearest = int(dist_sq.argmin())
            core = wf[self._core_start : self._core_end]
            norm = max(np.sqrt(core @ core), np.float32(1e-6))
            cosine = (core / norm) @ self._core_norm_waveforms[nearest]
            passed = (
                np.sqrt(max(dist_sq[nearest], 0.0)) <= self._max_distances[nearest]
                and cosine >= self._min_cosines[nearest]
            )
            return [
                SpikeSnippet(
                    timestamp=snip.timestamp,
                    channel_index=snip.channel_index,
                    waveform_uv=wf,
                    unit_id=int(self._unit_ids[nearest]) if passed else 0,
                    feature_coords=(wf - self._basis_mean) @ self._basis_T,
                )
            ]

        waveforms = np.stack([s.waveform_uv for s in snippets])
        projected = (waveforms - self._basis_mean) @ self._basis_T

        # 全窗 L2 平方距离（零 3D 分配 BLAS 矩阵乘法）+ 主峰核心窗余弦相似度双门限匹配
        wf_sq = np.sum(waveforms * waveforms, axis=1, keepdims=True)
        sq_dists = wf_sq + self._mean_sq_norms[None, :] - 2.0 * (
            waveforms @ self._mean_waveforms.T
        )
        core_wfs = waveforms[:, self._core_start : self._core_end]
        core_norms = np.maximum(
            np.linalg.norm(core_wfs, axis=1, keepdims=True), np.float32(1e-6)
        )
        cos_sims = (core_wfs / core_norms) @ self._core_norm_waveforms.T

        nearest_idx = np.argmin(sq_dists, axis=1)
        row_ids = np.arange(len(snippets))
        best_l2 = np.sqrt(np.maximum(sq_dists[row_ids, nearest_idx], np.float32(0.0)))
        best_cos = cos_sims[row_ids, nearest_idx]
        accepted = (best_l2 <= self._max_distances[nearest_idx]) & (
            best_cos >= self._min_cosines[nearest_idx]
        )

        matched: list[SpikeSnippet] = []
        for idx, snip in enumerate(snippets):
            uid = int(self._unit_ids[nearest_idx[idx]]) if accepted[idx] else 0
            matched.append(
                SpikeSnippet(
                    timestamp=snip.timestamp,
                    channel_index=snip.channel_index,
                    waveform_uv=snip.waveform_uv,
                    unit_id=uid,
                    feature_coords=projected[idx].astype(np.float32, copy=True),
                )
            )
        return matched


@register_sorter
class HybridTemplateMatchSorter(BaseSpikeSorter):
    """内置 SVD/GMM 建模，支持通过 external_calibrator 或 load_templates 注入外部模板。"""

    name = "spikeinterface_hybrid"
    display_name = "混合模板匹配 (内置 SVD/GMM 或外部模板)"
    supports_multichannel = False

    def __init__(
        self,
        n_components: int = 3,
        max_units_per_channel: int = 4,
        min_calib_spikes: int = 12,
        min_cosine_similarity: float = 0.72,
        rejection_sigma: float = 4.0,
        min_rejection_distance: float = 18.0,
        auto_threshold_mode: str = "manual",
        threshold_multiplier: float = 4.5,
        min_abs_threshold_uv: float = 20.0,
        pre_samples: int = 20,
        post_samples: int = 40,
        refractory_ms: float = 1.0,
        use_spikeinterface: bool = False,
        external_calibrator: ExternalCalibratorFn | None = None,
        reject_coincident_artifacts: bool = True,
        coincidence_artifact_ratio: float = 0.5,
        coincidence_min_channels: int = 8,
        coincidence_window_ms: float = 0.3,
    ) -> None:
        if auto_threshold_mode not in ("manual", "mad", "rms"):
            raise ValueError(f"不支持的 auto_threshold_mode：{auto_threshold_mode!r}")
        self._n_components = int(n_components)
        self._max_units_per_channel = int(max_units_per_channel)
        self._min_calib_spikes = int(min_calib_spikes)
        self._min_cosine_similarity = float(min_cosine_similarity)
        self._rejection_sigma = float(rejection_sigma)
        self._min_rejection_distance = float(min_rejection_distance)
        self._auto_threshold_mode = auto_threshold_mode
        self._threshold_multiplier = float(threshold_multiplier)
        self._min_abs_threshold_uv = float(min_abs_threshold_uv)
        self._pre_samples = int(pre_samples)
        self._post_samples = int(post_samples)
        self._refractory_ms = float(refractory_ms)
        if use_spikeinterface and external_calibrator is None:
            warnings.warn(
                "未配置外部校准器，将使用内置 SVD/GMM。"
                "若要使用 SpikeInterface 模板，请传入 external_calibrator 或用 load_templates。",
                RuntimeWarning,
                stacklevel=2,
            )
        self._calibration_backend: str | None = None
        self._external_calibrator = external_calibrator
        self._reject_coincident_artifacts = bool(reject_coincident_artifacts)
        self._coincidence_artifact_ratio = float(coincidence_artifact_ratio)
        self._coincidence_min_channels = int(coincidence_min_channels)
        self._coincidence_window_ms = float(coincidence_window_ms)

        self._sample_rate_hz: float = 30000.0
        self._thresholds_uv: dict[int, float] | float = -50.0
        self._probe_geometry: ProbeGeometry | None = None
        self._matchers: dict[int, _ChannelTemplateMatcher] = {}
        self._detector = self._make_detector()

    @property
    def is_calibrated(self) -> bool:
        return any(m.is_ready for m in self._matchers.values())

    @property
    def calibration_backend(self) -> str | None:
        """实际在用的模板来源，未校准或本次未生成模板时为 None。"""
        return self._calibration_backend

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
        self.reset()
        self._sample_rate_hz = float(sample_rate_hz)
        self._thresholds_uv = (
            thresholds_uv.copy() if isinstance(thresholds_uv, dict) else float(thresholds_uv)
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

    def load_templates(self, templates: Sequence[UnitTemplate]) -> list[UnitTemplate]:
        """直接载入离线阶段（如 SpikeInterface/Kilosort/MountainSort）导出的模板。"""
        grouped: dict[int, list[UnitTemplate]] = defaultdict(list)
        for tpl in templates:
            grouped[tpl.channel_index].append(tpl)

        self.reset()
        loaded: list[UnitTemplate] = []
        for ch_idx, ch_tpls in sorted(grouped.items()):
            matcher = _ChannelTemplateMatcher(
                channel_index=ch_idx,
                sample_rate_hz=self._sample_rate_hz,
                n_components=self._n_components,
                min_cosine_similarity=self._min_cosine_similarity,
                rejection_sigma=self._rejection_sigma,
                min_rejection_distance=self._min_rejection_distance,
            )
            matcher.load_templates(ch_tpls)
            self._matchers[ch_idx] = matcher
            loaded.extend(matcher.templates)
        if loaded:
            self._calibration_backend = "external_templates"
        return loaded

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        per_ch_samples: dict[int, list[np.ndarray]] = defaultdict(list)
        for block in blocks:
            block.validate()
            for row_idx, ch_raw in enumerate(block.channel_indices):
                per_ch_samples[int(ch_raw)].append(block.samples_uv[row_idx])

        noise_method = "rms" if self._auto_threshold_mode == "rms" else "mad"
        per_ch_noise: dict[int, float] = {
            ch_idx: float(estimate_noise_std_uv(np.concatenate(chunks), method=noise_method))
            for ch_idx, chunks in per_ch_samples.items()
        }
        if self._auto_threshold_mode in ("mad", "rms"):
            for ch_idx, sigma in per_ch_noise.items():
                thr = -max(self._threshold_multiplier * sigma, self._min_abs_threshold_uv)
                self.set_channel_threshold(ch_idx, thr)

        if self._external_calibrator is not None:
            thr_arg: dict[int, float] | float = (
                self._thresholds_uv.copy()
                if isinstance(self._thresholds_uv, dict)
                else self._thresholds_uv
            )
            ext_templates = self._external_calibrator(blocks, self._sample_rate_hz, thr_arg)
            return self.load_templates(ext_templates)

        calib_detector = self._make_detector()
        per_ch_snips: dict[int, list[SpikeSnippet]] = defaultdict(list)
        for block in blocks:
            snips, _, _ = calib_detector.process_block(block, thresholds_uv=self._thresholds_uv)
            for snip in snips:
                per_ch_snips[snip.channel_index].append(snip)

        self.reset()
        all_templates: list[UnitTemplate] = []
        for ch_idx, snips in sorted(per_ch_snips.items()):
            if len(snips) < self._min_calib_spikes:
                continue
            matcher = _ChannelTemplateMatcher(
                channel_index=ch_idx,
                sample_rate_hz=self._sample_rate_hz,
                n_components=self._n_components,
                min_cosine_similarity=self._min_cosine_similarity,
                rejection_sigma=self._rejection_sigma,
                min_rejection_distance=self._min_rejection_distance,
            )
            tpls = matcher.fit_builtin_svd(
                snips,
                max_units=self._max_units_per_channel,
                min_spikes=self._min_calib_spikes,
                noise_std_uv=per_ch_noise.get(ch_idx, 8.0),
                backend_name="builtin_svd_fallback",
            )
            if tpls:
                self._matchers[ch_idx] = matcher
                all_templates.extend(tpls)
        if all_templates:
            self._calibration_backend = "builtin_svd_fallback"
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
            matcher = self._matchers.get(ch_idx)
            if matcher is not None and matcher.is_ready:
                results.extend(matcher.match_batch(snips))
            else:
                results.extend(snips)

        results.sort(key=lambda s: (s.timestamp, s.channel_index))
        return results

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        if channel_index is not None:
            matcher = self._matchers.get(channel_index)
            return matcher.templates if matcher is not None else []
        templates: list[UnitTemplate] = []
        for ch_idx in sorted(self._matchers):
            templates.extend(self._matchers[ch_idx].templates)
        return templates

    def reset(self) -> None:
        self._calibration_backend = None
        self._matchers.clear()
        self._detector.reset()
