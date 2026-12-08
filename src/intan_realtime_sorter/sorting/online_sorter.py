"""两阶段在线 Spike 分选：短时校准（PCA+GMM）+ 毫秒级向量化模板匹配。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from ..core.types import SpikeSnippet, UnitTemplate, WaveformBlock


def detect_spikes_in_block(
    block: WaveformBlock,
    thresholds_uv: dict[int, float] | float = -50.0,
    pre_samples: int = 20,
    post_samples: int = 40,
    refractory_samples: int = 30,
) -> list[SpikeSnippet]:
    """在 WaveformBlock 中检测负向过阈值事件，并截取峰值对齐的 Spike 片段。"""
    block.validate()
    num_channels, num_samples = block.samples_uv.shape
    snippet_len = pre_samples + post_samples
    if num_samples < snippet_len:
        return []

    snippets: list[SpikeSnippet] = []
    search_window = min(12, post_samples)

    for row_idx in range(num_channels):
        ch_idx = int(block.channel_indices[row_idx])
        thr = (
            float(thresholds_uv.get(ch_idx, -50.0))
            if isinstance(thresholds_uv, dict)
            else float(thresholds_uv)
        )
        trace = block.samples_uv[row_idx]
        # 只保留完整 [pre_samples, post_samples) 片段完全落在当前块内的触发点
        idx = pre_samples
        max_idx = num_samples - post_samples
        while idx < max_idx:
            if trace[idx] <= thr and trace[idx - 1] > thr:
                local_end = min(max_idx, idx + search_window)
                peak_idx = idx + int(np.argmin(trace[idx:local_end]))
                start = peak_idx - pre_samples
                end = peak_idx + post_samples
                if start >= 0 and end <= num_samples:
                    wf = trace[start:end].astype(np.float32, copy=True)
                    snippets.append(
                        SpikeSnippet(
                            timestamp=block.timestamp_start + peak_idx,
                            channel_index=ch_idx,
                            waveform_uv=wf,
                            unit_id=0,
                        )
                    )
                    idx = peak_idx + refractory_samples
                    continue
            idx += 1

    return snippets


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
    """单通道两阶段分选器：校准阶段用 PCA + BIC 自动选簇 GMM，在线阶段用向量化距离匹配。"""

    def __init__(self, channel_index: int, n_components: int = 3) -> None:
        self.channel_index = channel_index
        self.n_components = n_components
        self._pca: PCA | None = None
        self._templates: list[UnitTemplate] = []
        self._pca_centers: np.ndarray | None = None  # 形状: (K, D)
        self._max_distances: np.ndarray | None = None  # 形状: (K,)
        self._unit_ids: np.ndarray | None = None  # 形状: (K,)

    @property
    def is_calibrated(self) -> bool:
        return self._pca is not None and len(self._templates) > 0

    @property
    def templates(self) -> list[UnitTemplate]:
        return list(self._templates)

    def fit_calibration(
        self,
        snippets: Sequence[SpikeSnippet],
        max_units: int = 4,
        min_spikes: int = 12,
        random_state: int = 42,
    ) -> list[UnitTemplate]:
        """利用校准期片段拟合 PCA + GMM，并锁定各单元模板与拒识距离阈值。"""
        if len(snippets) < min_spikes:
            raise ValueError(
                f"通道 {self.channel_index} 至少需要 {min_spikes} 个 Spike 才能校准，"
                f"当前仅收集到 {len(snippets)} 个"
            )

        waveforms = np.vstack([s.waveform_uv for s in snippets]).astype(np.float32)
        n_samples, n_features = waveforms.shape
        n_comp = min(self.n_components, n_samples, n_features)
        pca = PCA(n_components=n_comp, random_state=random_state)
        projected = pca.fit_transform(waveforms)

        max_k = min(max_units, max(1, n_samples // 6))
        best_gmm: GaussianMixture | None = None
        best_bic = float("inf")
        for k in range(1, max_k + 1):
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                reg_covar=1e-4,
                random_state=random_state,
            )
            gmm.fit(projected)
            bic = float(gmm.bic(projected))
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm

        assert best_gmm is not None
        labels = best_gmm.predict(projected)

        unique_labels = sorted(set(int(lbl) for lbl in labels))
        templates: list[UnitTemplate] = []
        centers: list[np.ndarray] = []
        max_dists: list[float] = []
        unit_ids: list[int] = []

        ts_span = max(s.timestamp for s in snippets) - min(s.timestamp for s in snippets)
        duration_s = max(1e-3, float(ts_span) / 30000.0)

        for new_uid, raw_lbl in enumerate(unique_labels, start=1):
            mask = labels == raw_lbl
            cluster_wfs = waveforms[mask]
            cluster_proj = projected[mask]
            center = np.mean(cluster_proj, axis=0).astype(np.float32)
            dists = np.linalg.norm(cluster_proj - center, axis=1)
            dist_mean = float(np.mean(dists))
            dist_std = float(np.std(dists))
            max_dist = max(dist_mean + 3.5 * dist_std, 25.0)
            mean_wf = np.mean(cluster_wfs, axis=0).astype(np.float32)

            templates.append(
                UnitTemplate(
                    channel_index=self.channel_index,
                    unit_id=new_uid,
                    mean_waveform_uv=mean_wf,
                    pca_center=center,
                    max_distance=max_dist,
                    firing_rate_hz=float(np.sum(mask)) / duration_s,
                )
            )
            centers.append(center)
            max_dists.append(max_dist)
            unit_ids.append(new_uid)

        self._pca = pca
        self._templates = templates
        self._pca_centers = np.vstack(centers).astype(np.float32)
        self._max_distances = np.asarray(max_dists, dtype=np.float32)
        self._unit_ids = np.asarray(unit_ids, dtype=np.int32)
        return self.templates

    def predict_batch(self, snippets: Sequence[SpikeSnippet]) -> list[SpikeSnippet]:
        """使用向量化 PCA 投影与模板最近邻距离，批量打上 unit_id 标签。"""
        if not snippets:
            return []
        if not self.is_calibrated:
            return [
                SpikeSnippet(
                    timestamp=s.timestamp,
                    channel_index=s.channel_index,
                    waveform_uv=s.waveform_uv,
                    unit_id=0,
                )
                for s in snippets
            ]

        assert self._pca is not None
        assert self._pca_centers is not None
        assert self._max_distances is not None
        assert self._unit_ids is not None

        waveforms = np.vstack([s.waveform_uv for s in snippets]).astype(np.float32)
        projected = self._pca.transform(waveforms).astype(np.float32)  # (N, D)
        # 计算每个片段到所有已校准单元中心的欧氏距离 -> (N, K)
        dists = np.linalg.norm(
            projected[:, None, :] - self._pca_centers[None, :, :],
            axis=2,
        )
        nearest_idx = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(len(snippets)), nearest_idx]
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
                )
            )
        return assigned
