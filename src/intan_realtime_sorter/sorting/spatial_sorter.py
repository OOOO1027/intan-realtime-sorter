"""基于 ProbeGeometry 的多通道空间联合分选插件（支持跨通道同步去重与 PCA+GMM）。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import PCA

from ..core.channel_map import SPATIAL_RADIUS_UM
from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter
from .clustering import select_cluster_labels
from .decision import Decision, unassigned
from .online_sorter import (
    _StreamingBlockDetector,
    compute_isi_violation_rate,
    estimate_noise_std_uv,
    merge_similar_clusters,
)
from .registry import register_sorter


class _SpatialGroupModel:
    """单个空间电极邻域组的多通道 PCA + GMM 联合分选子模型。"""

    def __init__(
        self,
        group_id: int,
        group_channels: list[int],
        n_components: int = 3,
        sample_rate_hz: float = 30000.0,
        rejection_sigma: float = 4.0,
        min_rejection_distance: float = 18.0,
        cluster_method: str = "gmm",
        algorithm_name: str = "spatial_pca_gmm",
    ) -> None:
        self.group_id = group_id
        self.group_channels = sorted(group_channels)
        self.n_components = n_components
        self.sample_rate_hz = sample_rate_hz
        self.rejection_sigma = float(rejection_sigma)
        self.min_rejection_distance = float(min_rejection_distance)
        self.cluster_method = cluster_method
        self.algorithm_name = algorithm_name

        self._pca_mean: np.ndarray | None = None
        self._pca_components_T: np.ndarray | None = None
        self._feature_centers: np.ndarray | None = None
        self._center_sq_norms: np.ndarray | None = None
        self._max_distances: np.ndarray | None = None
        self._cluster_unit_ids: np.ndarray | None = None
        self._templates: list[UnitTemplate] = []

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

    def fit(
        self,
        snippets: Sequence[SpikeSnippet],
        spatial_vectors: np.ndarray,
        max_units: int = 6,
        min_spikes: int = 12,
        random_state: int = 42,
        per_ch_noise: dict[int, float] | None = None,
    ) -> list[UnitTemplate]:
        n_samples, n_features = spatial_vectors.shape
        if n_samples < min_spikes:
            return []

        n_comp = min(self.n_components, n_samples, n_features)
        pca = PCA(n_components=n_comp, random_state=random_state)
        projected64 = pca.fit_transform(spatial_vectors).astype(np.float64)
        projected = projected64.astype(np.float32)

        waveforms = np.vstack([s.waveform_uv for s in snippets]).astype(np.float32)
        labels = select_cluster_labels(
            self.cluster_method,
            projected64,
            waveforms,
            max_units=max_units,
            random_state=random_state,
        )

        all_ts = np.asarray([s.timestamp for s in snippets], dtype=np.int64)
        winner_chs = np.asarray([s.channel_index for s in snippets], dtype=np.int32)

        # 按主通道分组对同通道内过分裂的子簇执行波形相似合并，避免误并不同通道神经元
        ch_cluster_groups: dict[int, list[int]] = defaultdict(list)
        for raw_lbl in sorted(set(int(x) for x in labels.tolist())):
            sub_chs = winner_chs[labels == raw_lbl]
            uniq_c, cnt_c = np.unique(sub_chs, return_counts=True)
            dom_ch = int(uniq_c[int(np.argmax(cnt_c))])
            ch_cluster_groups[dom_ch].append(raw_lbl)

        final_labels = labels.astype(np.int32, copy=True)
        next_lbl_base = 0
        remapped = np.zeros_like(final_labels)
        for dom_ch in sorted(ch_cluster_groups):
            raw_lbls = ch_cluster_groups[dom_ch]
            mask_ch = np.isin(final_labels, raw_lbls)
            sub_merged = merge_similar_clusters(final_labels[mask_ch], waveforms[mask_ch])
            remapped[mask_ch] = sub_merged + next_lbl_base
            next_lbl_base += int(np.max(sub_merged)) + 1
        labels = remapped

        ts_span = int(np.max(all_ts) - np.min(all_ts))
        duration_s = max(1e-3, float(ts_span) / self.sample_rate_hz)

        unique_labels = sorted(set(int(lbl) for lbl in labels))

        templates: list[UnitTemplate] = []
        centers: list[np.ndarray] = []
        max_dists: list[float] = []
        unit_ids: list[int] = []

        for raw_lbl in unique_labels:
            mask = labels == raw_lbl
            cluster_wfs = waveforms[mask]
            cluster_proj = projected[mask]
            cluster_ts = all_ts[mask]
            cluster_chs = winner_chs[mask]

            # 选取该簇出现次数最多的主通道作为归属通道
            uniq_ch, ch_counts = np.unique(cluster_chs, return_counts=True)
            primary_ch = int(uniq_ch[int(np.argmax(ch_counts))])
            # 组内编号唯一，来源道改变时仍能反查同一个模板。
            uid = len(templates) + 1

            center = np.mean(cluster_proj, axis=0).astype(np.float32)
            dists = np.linalg.norm(cluster_proj - center, axis=1)
            med_d = float(np.median(dists))
            mad_d = float(1.4826 * np.median(np.abs(dists - med_d)))
            # 判别仍用全簇的空间特征，模板电压与噪声只用主道自己的记录。
            mean_wf = np.mean(cluster_wfs[cluster_chs == primary_ch], axis=0).astype(np.float32)
            scale_floor = max(
                self.min_rejection_distance, 0.22 * float(np.linalg.norm(cluster_wfs.mean(axis=0)))
            )
            max_dist = max(med_d + self.rejection_sigma * max(mad_d, 1e-3), scale_floor)

            isi_viol = compute_isi_violation_rate(cluster_ts, self.sample_rate_hz)
            noise_std = (
                float(per_ch_noise.get(primary_ch, 8.0)) if per_ch_noise is not None else 8.0
            )
            snr = abs(float(np.min(mean_wf))) / max(noise_std, 1e-3)

            templates.append(
                UnitTemplate(
                    channel_index=primary_ch,
                    unit_id=uid,
                    mean_waveform_uv=mean_wf,
                    feature_center=center,
                    max_distance=max_dist,
                    firing_rate_hz=float(np.sum(mask)) / duration_s,
                    extra={
                        "algorithm": self.algorithm_name,
                        "cluster_method": self.cluster_method,
                        "group_id": self.group_id,
                        "group_channels": list(self.group_channels),
                        "n_calib_spikes": int(np.sum(mask)),
                        "isi_violation_rate": isi_viol,
                        "snr": snr,
                    },
                )
            )
            centers.append(center)
            max_dists.append(max_dist)
            unit_ids.append(uid)

        self._pca_mean = pca.mean_.astype(np.float32)
        self._pca_components_T = pca.components_.T.astype(np.float32)
        self._templates = templates
        self._feature_centers = np.vstack(centers).astype(np.float32)
        self._center_sq_norms = np.sum(self._feature_centers ** 2, axis=1).astype(np.float32)
        self._max_distances = np.asarray(max_dists, dtype=np.float32)
        self._cluster_unit_ids = np.asarray(unit_ids, dtype=np.int32)
        return self.templates

    def predict(
        self,
        snippets: Sequence[SpikeSnippet],
        spatial_vectors: np.ndarray,
    ) -> list[SpikeSnippet]:
        if not snippets:
            return []
        if not self.is_calibrated:
            return [unassigned(s, "未校准") for s in snippets]

        assert self._pca_mean is not None
        assert self._pca_components_T is not None
        assert self._feature_centers is not None
        assert self._center_sq_norms is not None
        assert self._max_distances is not None
        assert self._cluster_unit_ids is not None

        projected = ((spatial_vectors - self._pca_mean) @ self._pca_components_T).astype(
            np.float32
        )
        proj_sq = np.sum(projected * projected, axis=1, keepdims=True)
        sq_dists = proj_sq + self._center_sq_norms[None, :] - 2.0 * (
            projected @ self._feature_centers.T
        )
        nearest_idx = np.argmin(sq_dists, axis=1)
        row_ids = np.arange(len(snippets))
        nearest_dist = np.sqrt(np.maximum(sq_dists[row_ids, nearest_idx], np.float32(0.0)))
        accepted = nearest_dist <= self._max_distances[nearest_idx]

        results: list[SpikeSnippet] = []
        for idx, snip in enumerate(snippets):
            if accepted[idx]:
                c_idx = int(nearest_idx[idx])
                uid = int(self._cluster_unit_ids[c_idx])
            else:
                uid = 0
            results.append(
                Decision(
                    timestamp=snip.timestamp,
                    channel_index=snip.channel_index,
                    waveform_uv=snip.waveform_uv,
                    unit_id=uid,
                    u0_reason="" if uid else "模板不匹配",
                    feature_coords=projected[idx].astype(np.float32, copy=True),
                )
            )
        return results


@register_sorter
class SpatialMultiChannelSorter(BaseSpikeSorter):
    """基于 ProbeGeometry（无几何时按连续 4 通道）的多通道局部联合聚类分选器。"""

    name = "spatial_pca_gmm"
    display_name = "PCA + GMM"
    supports_multichannel = True

    def __init__(
        self,
        n_components: int = 3,
        max_units_per_group: int = 6,
        max_units: int | None = None,
        cluster_method: str = "gmm",
        min_calib_spikes: int = 12,
        spatial_radius_um: float = SPATIAL_RADIUS_UM,
        max_group_size: int = 4,
        coincidence_samples: int = 8,
        auto_threshold_mode: str = "manual",
        threshold_multiplier: float = 4.5,
        min_abs_threshold_uv: float = 20.0,
        pre_samples: int = 20,
        post_samples: int = 40,
        refractory_ms: float = 1.0,
        rejection_sigma: float = 4.0,
        min_rejection_distance: float = 18.0,
        reject_coincident_artifacts: bool = True,
        coincidence_artifact_ratio: float = 0.5,
        coincidence_min_channels: int = 8,
        coincidence_window_ms: float = 0.3,
    ) -> None:
        if auto_threshold_mode not in ("manual", "mad", "rms"):
            raise ValueError(f"不支持的 auto_threshold_mode：{auto_threshold_mode!r}")
        self._cluster_method = cluster_method
        self._n_components = int(n_components)
        self._max_units_per_group = int(
            max_units if max_units is not None else max_units_per_group
        )
        self._min_calib_spikes = int(min_calib_spikes)
        self._spatial_radius_um = float(spatial_radius_um)
        self._max_group_size = max(1, int(max_group_size))
        self._coincidence_samples = max(0, int(coincidence_samples))
        self._auto_threshold_mode = auto_threshold_mode
        self._threshold_multiplier = float(threshold_multiplier)
        self._min_abs_threshold_uv = float(min_abs_threshold_uv)
        self._pre_samples = int(pre_samples)
        self._post_samples = int(post_samples)
        self._refractory_ms = float(refractory_ms)
        self._rejection_sigma = float(rejection_sigma)
        self._min_rejection_distance = float(min_rejection_distance)
        self._reject_coincident_artifacts = bool(reject_coincident_artifacts)
        self._coincidence_artifact_ratio = float(coincidence_artifact_ratio)
        self._coincidence_min_channels = int(coincidence_min_channels)
        self._coincidence_window_ms = float(coincidence_window_ms)

        self._sample_rate_hz: float = 30000.0
        self._thresholds_uv: dict[int, float] | float = -50.0
        self._probe_geometry: ProbeGeometry | None = None
        self._ch_to_group: dict[int, int] = {}
        self._group_channels: dict[int, list[int]] = {}
        self._models: dict[int, _SpatialGroupModel] = {}
        self._detector = self._make_detector()

    @property
    def is_calibrated(self) -> bool:
        return any(model.is_calibrated for model in self._models.values())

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
        self._sample_rate_hz = float(sample_rate_hz)
        self._thresholds_uv = (
            dict(thresholds_uv) if isinstance(thresholds_uv, dict) else float(thresholds_uv)
        )
        if probe_geometry is not None:
            probe_geometry.validate()
        self._probe_geometry = probe_geometry
        self._rebuild_spatial_groups(probe_geometry)
        self._detector = self._make_detector()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if isinstance(self._thresholds_uv, float):
            default_thr = self._thresholds_uv
            self._thresholds_uv = defaultdict(lambda: default_thr)
        self._thresholds_uv[channel_index] = float(threshold_uv)

    def _rebuild_spatial_groups(self, probe_geometry: ProbeGeometry | None) -> None:
        self._ch_to_group.clear()
        self._group_channels.clear()
        if probe_geometry is None or probe_geometry.channel_indices.size == 0:
            return

        ch_list = [int(ch) for ch in probe_geometry.channel_indices.tolist()]
        if probe_geometry.group_ids is not None:
            grouped: dict[int, list[int]] = defaultdict(list)
            for ch, gid in zip(ch_list, probe_geometry.group_ids.tolist()):
                grouped[int(gid)].append(ch)
            for gid, members in grouped.items():
                sorted_members = sorted(members)
                self._group_channels[gid] = sorted_members
                for ch in sorted_members:
                    self._ch_to_group[ch] = gid
            return

        # 无显式 group_ids 时，按空间欧氏距离构图拆分邻域组
        pos = probe_geometry.positions_um
        n = len(ch_list)
        diff = pos[:, None, :] - pos[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=2)
        adj = dist_mat <= self._spatial_radius_um

        visited = [False] * n
        gid = 0
        for i in range(n):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in np.nonzero(adj[cur])[0].tolist():
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            comp.sort(key=lambda idx: ch_list[idx])
            for offset in range(0, len(comp), self._max_group_size):
                chunk = sorted(ch_list[idx] for idx in comp[offset : offset + self._max_group_size])
                self._group_channels[gid] = chunk
                for ch in chunk:
                    self._ch_to_group[ch] = gid
                gid += 1

    def _resolve_group(self, channel_index: int) -> tuple[int, list[int]]:
        gid = self._ch_to_group.get(channel_index)
        if gid is not None:
            return gid, self._group_channels[gid]
        # 未提供探针坐标时按连续 max_group_size 通道自动划分局部电极组
        auto_gid = -1 - (channel_index // self._max_group_size)
        if auto_gid not in self._group_channels:
            base = (channel_index // self._max_group_size) * self._max_group_size
            members = list(range(base, base + self._max_group_size))
            self._group_channels[auto_gid] = members
            for ch in members:
                self._ch_to_group[ch] = auto_gid
        return auto_gid, self._group_channels[auto_gid]

    def _extract_group_events(
        self,
        block: WaveformBlock,
        detector: _StreamingBlockDetector,
    ) -> dict[int, tuple[list[SpikeSnippet], np.ndarray]]:
        """检测并按空间组去重同时间戳跨通道重复触发，提取波形+空间幅值联合向量。"""
        raw_snippets, combined_samples, combined_ts_start = detector.process_block(
            block,
            thresholds_uv=self._thresholds_uv,
        )
        if not raw_snippets:
            return {}

        ch_to_row = {int(ch): row for row, ch in enumerate(block.channel_indices.tolist())}
        per_group_raw: dict[int, list[SpikeSnippet]] = defaultdict(list)
        for snip in raw_snippets:
            gid, _ = self._resolve_group(snip.channel_index)
            per_group_raw[gid].append(snip)

        n_samples = combined_samples.shape[1]
        extracted: dict[int, tuple[list[SpikeSnippet], np.ndarray]] = {}

        for gid, snips in per_group_raw.items():
            # 按时间和峰值深度排序，做同组时间窗内共发去重（只保留负峰最深的主通道）
            # 上一批的主道已经交出，窗内迟到的邻道不能再次分组。
            last = detector.group_winners.get(gid)
            if last is not None:
                snips = [s for s in snips if s.timestamp > last + self._coincidence_samples]
                if not snips:
                    continue
            snips.sort(key=lambda s: s.timestamp)
            winners: list[SpikeSnippet] = []
            cluster: list[SpikeSnippet] = [snips[0]]
            for snip in snips[1:]:
                if snip.timestamp - cluster[0].timestamp <= self._coincidence_samples:
                    cluster.append(snip)
                else:
                    winners.append(min(cluster, key=lambda s: float(np.min(s.waveform_uv))))
                    cluster = [snip]
            winners.append(min(cluster, key=lambda s: float(np.min(s.waveform_uv))))

            detector.group_winners[gid] = winners[-1].timestamp
            group_chs = self._group_channels[gid]
            g_len = len(group_chs)
            feat_rows: list[np.ndarray] = []
            for win in winners:
                peak_idx = win.timestamp - combined_ts_start
                lo = max(0, peak_idx - 2)
                hi = min(n_samples, peak_idx + 3)
                spatial_amps = np.zeros(g_len, dtype=np.float32)
                for slot_idx, ch in enumerate(group_chs):
                    row = ch_to_row.get(ch)
                    if row is not None and lo < hi:
                        spatial_amps[slot_idx] = float(np.min(combined_samples[row, lo:hi]))
                feat_rows.append(np.concatenate([win.waveform_uv, spatial_amps]))

            extracted[gid] = (winners, np.vstack(feat_rows).astype(np.float32))

        return extracted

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

        calib_detector = self._make_detector()
        group_snips: dict[int, list[SpikeSnippet]] = defaultdict(list)
        group_feats: dict[int, list[np.ndarray]] = defaultdict(list)

        for block in blocks:
            extracted = self._extract_group_events(block, calib_detector)
            for gid, (winners, feats) in extracted.items():
                group_snips[gid].extend(winners)
                group_feats[gid].append(feats)

        self._models.clear()
        self._detector.reset()
        all_templates: list[UnitTemplate] = []
        for gid in sorted(group_snips):
            snips = group_snips[gid]
            if len(snips) < self._min_calib_spikes:
                continue
            feat_mat = np.vstack(group_feats[gid]).astype(np.float32)
            model = _SpatialGroupModel(
                group_id=gid,
                group_channels=self._group_channels[gid],
                n_components=self._n_components,
                sample_rate_hz=self._sample_rate_hz,
                rejection_sigma=self._rejection_sigma,
                min_rejection_distance=self._min_rejection_distance,
                cluster_method=self._cluster_method,
                algorithm_name=self.name,
            )
            tpls = model.fit(
                snips,
                feat_mat,
                max_units=self._max_units_per_group,
                min_spikes=self._min_calib_spikes,
                per_ch_noise=per_ch_noise,
            )
            if tpls:
                self._models[gid] = model
                all_templates.extend(tpls)

        return all_templates

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        extracted = self._extract_group_events(block, self._detector)
        if not extracted:
            return []

        results: list[SpikeSnippet] = []
        for gid, (winners, feats) in extracted.items():
            model = self._models.get(gid)
            if model is not None and model.is_calibrated:
                results.extend(model.predict(winners, feats))
            else:
                results.extend(unassigned(s, "未校准") for s in winners)

        results.sort(key=lambda s: (s.timestamp, s.channel_index))
        return results

    def template_channel_for(self, snippet: SpikeSnippet) -> int | None:
        """Return the current spatial template electrode, or None for an unassigned event."""
        gid = self._ch_to_group.get(snippet.channel_index)
        model = self._models.get(gid) if gid is not None else None
        if model is None or snippet.unit_id <= 0:
            return None
        return next(
            (t.channel_index for t in model.templates if t.unit_id == snippet.unit_id), None
        )

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        templates: list[UnitTemplate] = []
        for gid in sorted(self._models):
            for tpl in self._models[gid].templates:
                if channel_index is None or tpl.channel_index == channel_index:
                    templates.append(tpl)
        return templates

    def reset(self) -> None:
        self._models.clear()
        self._detector.reset()


@register_sorter
class PCAKMeansSpatialSorter(SpatialMultiChannelSorter):
    """多通道联合 PCA + K-means 分选（K 在 1…最大聚类数之间自动选择）。"""

    name = "pca_kmeans_multichannel"
    display_name = "PCA + K-means"
    supports_multichannel = True

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("cluster_method", "kmeans")
        super().__init__(**kwargs)


@register_sorter
class PCABayesSpatialSorter(SpatialMultiChannelSorter):
    """多通道联合 PCA + 贝叶斯 EM（变分贝叶斯 GMM）分选。"""

    name = "pca_bayes_multichannel"
    display_name = "PCA + Bayesian EM"
    supports_multichannel = True

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("cluster_method", "bayes")
        super().__init__(**kwargs)
