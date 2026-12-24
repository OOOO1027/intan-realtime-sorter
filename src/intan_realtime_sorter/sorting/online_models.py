"""在线增量分选：PCA 特征空间 + GMM / K-means / Bayesian EM，无需校准模板。

每个通道（多通道模式为每个电极组）维护一个滚动窗口，模型随数据持续更新；
Spike 一到就用当前模型分类，模型未就绪时输出 unit 0，不存在单独的“校准阶段”。
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter
from .online_sorter import _StreamingBlockDetector
from .registry import register_sorter
from .spatial_sorter import SpatialMultiChannelSorter

_WINDOW = 192
_MIN_SAMPLES = 16
_REFIT_EVERY = 96
_PCA_DIM = 3
_CONFIDENCE = 0.55

# GMM/PCA 拟合是 CPU 密集且各通道模型相互独立，用多线程并行拟合，
# 避免全通道分选时单线程拟合排队拖慢分类（模型就绪前一律输出 U0）。
_FIT_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="online-fit")


class _RollingModel:
    """单通道/单组的滚动 PCA + 聚类模型（拟合在后台线程执行）。"""

    def __init__(
        self,
        method: str,
        max_units: int = 4,
        window: int = _WINDOW,
        min_samples: int = _MIN_SAMPLES,
        refit_every: int = _REFIT_EVERY,
        confidence: float = _CONFIDENCE,
    ) -> None:
        self.method = method
        self.max_units = max(1, int(max_units))
        self.window = int(window)
        self.min_samples = int(min_samples)
        self.refit_every = int(refit_every)
        self.confidence = float(confidence)

        self._lock = threading.Lock()
        self._buffer: deque[np.ndarray] = deque(maxlen=self.window)
        self._since_fit = 0
        self._pending = False
        self._inflight = False
        self._pca: PCA | None = None
        self._pca_mean: np.ndarray | None = None
        self._pca_components: np.ndarray | None = None
        self._model: object | None = None
        self._centers: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._variances: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._comp_uid: dict[int, int] = {}
        self._unit_centers: dict[int, np.ndarray] = {}
        self._next_uid = 1
        self._reject_radius = 1.0

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def pending(self) -> bool:
        with self._lock:
            return self._pending and not self._inflight

    def add(self, feature: np.ndarray) -> None:
        with self._lock:
            self._buffer.append(np.asarray(feature, dtype=np.float32).ravel())
            self._since_fit += 1
            if len(self._buffer) >= self.min_samples and (
                self._model is None or self._since_fit >= self.refit_every
            ):
                self._pending = True

    def _cluster(self, projected: np.ndarray):
        n = projected.shape[0]
        min_count = max(6, int(0.08 * n))
        if self.method == "kmeans":
            k = min(self.max_units, max(1, n // 24))
            model = KMeans(n_clusters=k, n_init=3, random_state=0).fit(projected)
            labels = model.labels_.astype(np.int32)
            centers = model.cluster_centers_.astype(np.float32)
            return model, labels, centers

        if self.method == "bayes":
            model = BayesianGaussianMixture(
                n_components=self.max_units,
                covariance_type="diag",
                weight_concentration_prior_type="dirichlet_process",
                weight_concentration_prior=1e-2,
                max_iter=100,
                reg_covar=1e-2,
                random_state=0,
            )
            model.fit(projected)
            labels = model.predict(projected).astype(np.int32)
            return model, labels, model.means_.astype(np.float32)

        best = None
        best_bic = float("inf")
        max_k = min(self.max_units, max(1, n // 24))
        for k in range(1, max_k + 1):
            gm = GaussianMixture(
                n_components=k, covariance_type="diag", reg_covar=1e-2, random_state=0
            )
            try:
                gm.fit(projected)
                cand = gm.predict(projected)
                counts = np.bincount(cand, minlength=k)
                if k > 1 and int(counts.min()) < min_count:
                    continue
                bic = float(gm.bic(projected))
            except ValueError:
                continue
            if bic < best_bic:
                best_bic = bic
                best = gm
        if best is None:
            best = GaussianMixture(n_components=1, covariance_type="diag", random_state=0)
            best.fit(projected)
        labels = best.predict(projected).astype(np.int32)
        return best, labels, best.means_.astype(np.float32)

    def _fit_snapshot(
        self,
        features: np.ndarray,
        prev_centers: dict[int, np.ndarray],
        next_uid: int,
    ) -> dict | None:
        n_comp = min(_PCA_DIM, features.shape[1], features.shape[0])
        try:
            pca = PCA(n_components=n_comp, random_state=0).fit(features)
            projected = pca.transform(features).astype(np.float32)
            model, labels, centers = self._cluster(projected)
        except ValueError:
            return None

        n = projected.shape[0]
        min_count = max(6, int(0.08 * n))
        unique, counts = np.unique(labels, return_counts=True)
        valid = {int(lbl) for lbl, cnt in zip(unique, counts) if int(cnt) >= min_count}
        if not valid:
            return None

        amps: dict[int, float] = {}
        for lbl in valid:
            comp_wave = features[labels == lbl, : min(60, features.shape[1])]
            amps[lbl] = abs(float(np.min(comp_wave))) if comp_wave.size else 0.0
        order = sorted(valid, key=lambda lbl: amps[lbl], reverse=True)

        # PCA 与聚类参数在同一次拟合中原子更新；把新簇均值反投影回原始波形空间，
        # 与上一轮单元中心匹配，避免基旋转后 unit_id 跳变。
        raw_centers = pca.inverse_transform(centers)
        comp_uid: dict[int, int] = {}
        used_uids: set[int] = set()
        for lbl in order:
            new_center = np.asarray(raw_centers[lbl], dtype=np.float32)
            best_uid: int | None = None
            best_cos = -1.0
            for uid, old_center in prev_centers.items():
                if uid in used_uids:
                    continue
                denom = float(np.linalg.norm(new_center) * np.linalg.norm(old_center))
                if denom <= 1e-9:
                    continue
                cos = float(np.dot(new_center, old_center) / denom)
                if cos > best_cos:
                    best_cos = cos
                    best_uid = uid
            if best_uid is not None and best_cos >= 0.90:
                comp_uid[lbl] = best_uid
                used_uids.add(best_uid)
            else:
                while next_uid in used_uids:
                    next_uid += 1
                comp_uid[lbl] = next_uid
                used_uids.add(next_uid)
                next_uid += 1

        reject = 1.0
        if self.method == "kmeans":
            d = np.linalg.norm(projected - centers[labels], axis=1)
            reject = max(2.5 * float(np.median(d)), 1e-3)
            means, variances, weights = centers, None, None
        else:
            reject = self.confidence
            means = np.asarray(model.means_, dtype=np.float32)
            variances = np.asarray(model.covariances_, dtype=np.float32)
            weights = np.asarray(model.weights_, dtype=np.float32)

        return {
            "pca": pca,
            "pca_mean": pca.mean_.astype(np.float32),
            "pca_components": pca.components_.astype(np.float32),
            "model": model,
            "centers": centers,
            "means": means,
            "variances": variances,
            "weights": weights,
            "comp_uid": comp_uid,
            "unit_centers": {
                uid: np.asarray(raw_centers[lbl], dtype=np.float32)
                for lbl, uid in comp_uid.items()
            },
            "next_uid": next_uid,
            "reject": reject,
        }

    def _apply_fit(self, fit: dict | None) -> bool:
        if fit is None:
            return False
        with self._lock:
            self._pca = fit["pca"]
            self._pca_mean = fit["pca_mean"]
            self._pca_components = fit["pca_components"]
            self._model = fit["model"]
            self._centers = fit["centers"]
            self._means = fit["means"]
            self._variances = fit["variances"]
            self._weights = fit["weights"]
            self._comp_uid = fit["comp_uid"]
            self._unit_centers = fit["unit_centers"]
            self._next_uid = fit["next_uid"]
            self._reject_radius = fit["reject"]
        return True

    def fit(self) -> bool:
        with self._lock:
            snapshot = np.asarray(list(self._buffer), dtype=np.float32)
            self._pending = False
            self._since_fit = 0
            prev = dict(self._unit_centers)
            next_uid = self._next_uid
        if snapshot.shape[0] < self.min_samples:
            return False
        return self._apply_fit(self._fit_snapshot(snapshot, prev, next_uid))

    def request_fit(self, executor) -> None:
        with self._lock:
            if not self._pending or self._inflight:
                return
            self._pending = False
            self._inflight = True
            snapshot = np.asarray(list(self._buffer), dtype=np.float32)
            self._since_fit = 0
            prev = dict(self._unit_centers)
            next_uid = self._next_uid

        def job() -> None:
            try:
                self._apply_fit(self._fit_snapshot(snapshot, prev, next_uid))
            finally:
                with self._lock:
                    self._inflight = False

        executor.submit(job)

    def predict(self, feature: np.ndarray) -> tuple[int, np.ndarray | None]:
        with self._lock:
            pca_mean = self._pca_mean
            pca_components = self._pca_components
            centers = self._centers
            means = self._means
            variances = self._variances
            weights = self._weights
            comp_uid = self._comp_uid
            reject = self._reject_radius
            ready = self._model is not None
        if not ready or pca_mean is None or pca_components is None:
            return 0, None
        vec = np.asarray(feature, dtype=np.float32).ravel()
        if vec.shape[0] != pca_mean.shape[0]:
            return 0, None
        projected = ((vec - pca_mean) @ pca_components.T).astype(np.float32)

        if self.method == "kmeans":
            if centers is None:
                return 0, projected
            dists = np.linalg.norm(centers - projected[None, :], axis=1)
            idx = int(np.argmin(dists))
            if float(dists[idx]) > reject:
                return 0, projected
            return int(comp_uid.get(idx, 0)), projected

        if means is None or variances is None or weights is None:
            return 0, projected
        var = np.maximum(variances, np.float32(1e-6))
        logp = -0.5 * np.sum(
            (projected[None, :] - means) ** 2 / var + np.log(2.0 * np.pi * var), axis=1
        ) + np.log(np.maximum(weights, np.float32(1e-12)))
        logp = logp - np.max(logp)
        proba = np.exp(logp)
        proba /= np.sum(proba)
        idx = int(np.argmax(proba))
        if float(proba[idx]) < self.confidence:
            return 0, projected
        return int(comp_uid.get(idx, 0)), projected

    def predict_batch(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """批量分类：features (N, W) → (unit_ids (N,), 特征坐标 (N, D) 或 None)。

        与逐条 ``predict`` 等价，把 PCA 投影 + GMM/kmeans 概率合并成整批矩阵运算。
        高发放率（如浅阈值检出大量事件）时每通道批量大，向量化显著摊薄 Python 开销。
        """
        with self._lock:
            pca_mean = self._pca_mean
            pca_components = self._pca_components
            centers = self._centers
            means = self._means
            variances = self._variances
            weights = self._weights
            comp_uid = self._comp_uid
            reject = self._reject_radius
            ready = self._model is not None
        feats = np.asarray(features, dtype=np.float32)
        n = int(feats.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.int32), None
        if not ready or pca_mean is None or pca_components is None:
            return np.zeros(n, dtype=np.int32), None
        if feats.shape[1] != pca_mean.shape[0]:
            return np.zeros(n, dtype=np.int32), None
        projected = ((feats - pca_mean) @ pca_components.T).astype(np.float32)
        rows = np.arange(n)
        if self.method == "kmeans":
            if centers is None:
                return np.zeros(n, dtype=np.int32), projected
            lut = np.array([comp_uid.get(i, 0) for i in range(centers.shape[0])], dtype=np.int32)
            dists = np.linalg.norm(centers[None, :, :] - projected[:, None, :], axis=2)
            idx = np.argmin(dists, axis=1)
            uids = lut[idx]
            uids[dists[rows, idx] > reject] = 0
            return uids, projected
        if means is None or variances is None or weights is None:
            return np.zeros(n, dtype=np.int32), projected
        var = np.maximum(variances, np.float32(1e-6))
        diff = projected[:, None, :] - means[None, :, :]
        logp = -0.5 * np.sum(
            diff ** 2 / var[None, :, :] + np.log(2.0 * np.pi * var)[None, :, :], axis=2
        ) + np.log(np.maximum(weights, np.float32(1e-12)))[None, :]
        logp = logp - np.max(logp, axis=1, keepdims=True)
        proba = np.exp(logp)
        proba /= np.sum(proba, axis=1, keepdims=True)
        idx = np.argmax(proba, axis=1)
        lut = np.array([comp_uid.get(i, 0) for i in range(means.shape[0])], dtype=np.int32)
        uids = lut[idx]
        uids[proba[rows, idx] < self.confidence] = 0
        return uids, projected

    def add_batch(self, features: np.ndarray) -> None:
        """批量喂入波形缓冲（供重拟合），等价于逐条 add。"""
        feats = np.asarray(features, dtype=np.float32)
        with self._lock:
            for row in feats:
                self._buffer.append(row.ravel())
            self._since_fit += int(feats.shape[0])
            if len(self._buffer) >= self.min_samples and (
                self._model is None or self._since_fit >= self.refit_every
            ):
                self._pending = True


class _OnlineSorterBase(BaseSpikeSorter):
    """在线增量分选器的公共检波/参数处理。"""

    supports_multichannel = False
    cluster_method = "gmm"

    def __init__(
        self,
        max_units: int = 4,
        max_units_per_channel: int | None = None,
        pre_samples: int = 20,
        post_samples: int = 40,
        refractory_ms: float = 1.0,
        peak_search_window: int = 12,
        auto_threshold_mode: str = "manual",
        threshold_multiplier: float = 3.5,
        min_abs_threshold_uv: float = 18.0,
    ) -> None:
        self._max_units = int(max_units if max_units_per_channel is None else max_units_per_channel)
        self._pre_samples = int(pre_samples)
        self._post_samples = int(post_samples)
        self._refractory_ms = float(refractory_ms)
        self._peak_search_window = int(peak_search_window)
        self._auto_threshold_mode = auto_threshold_mode
        self._threshold_multiplier = float(threshold_multiplier)
        self._min_abs_threshold_uv = float(min_abs_threshold_uv)
        self._sample_rate_hz = 30000.0
        self._thresholds_uv: dict[int, float] | float = -50.0
        self._detector = self._make_detector()

    def _refractory_samples(self) -> int:
        return max(1, int(round(self._refractory_ms * self._sample_rate_hz / 1000.0)))

    def _make_detector(self) -> _StreamingBlockDetector:
        return _StreamingBlockDetector(
            pre_samples=self._pre_samples,
            post_samples=self._post_samples,
            refractory_samples=self._refractory_samples(),
            peak_search_window=self._peak_search_window,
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
        self._detector = self._make_detector()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if isinstance(self._thresholds_uv, float):
            default = self._thresholds_uv
            self._thresholds_uv = defaultdict(lambda: default)
        self._thresholds_uv[channel_index] = float(threshold_uv)

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        """在线算法没有校准阶段；保留空实现以兼容 BaseSpikeSorter 契约。"""
        return []


@register_sorter
class OnlineGMMSorter(_OnlineSorterBase):
    name = "online_gmm"
    display_name = "PCA + GMM（在线）"
    cluster_method = "gmm"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._models: dict[int, _RollingModel] = {}

    @property
    def is_calibrated(self) -> bool:
        return any(m.ready for m in self._models.values())

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        raw, _, _ = self._detector.process_block(block, thresholds_uv=self._thresholds_uv)
        out: list[SpikeSnippet] = []
        for snip in raw:
            ch = int(snip.channel_index)
            model = self._models.get(ch)
            if model is None:
                model = _RollingModel(self.cluster_method, self._max_units)
                self._models[ch] = model
            uid, coords = model.predict(snip.waveform_uv)
            out.append(
                SpikeSnippet(
                    timestamp=snip.timestamp,
                    channel_index=ch,
                    waveform_uv=snip.waveform_uv,
                    unit_id=uid,
                    feature_coords=coords,
                )
            )
            model.add(snip.waveform_uv)
        for ch in sorted(self._models):
            if self._models[ch].pending:
                self._models[ch].request_fit(_FIT_EXECUTOR)
                break
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def process_blocks(self, blocks: Sequence[WaveformBlock]) -> list[SpikeSnippet]:
        """跨块批量分选：逐块检波（保持流式尾部状态），按通道攒批向量化分类。

        高负载（浅阈值检出大量事件）时，单块每通道 spike 少、但跨多块攒批后批量大，
        向量化显著摊薄逐条 Python 开销（真实高负载数据实测约 1.6× 提速）。
        """
        by_ch: dict[int, list] = defaultdict(list)
        for block in blocks:
            raw, _, _ = self._detector.process_block(block, thresholds_uv=self._thresholds_uv)
            for snip in raw:
                by_ch[int(snip.channel_index)].append(snip)
        out: list[SpikeSnippet] = []
        for ch, snips in by_ch.items():
            model = self._models.get(ch)
            if model is None:
                model = _RollingModel(self.cluster_method, self._max_units)
                self._models[ch] = model
            features = np.stack([s.waveform_uv for s in snips])
            uids, coords = model.predict_batch(features)
            for i, snip in enumerate(snips):
                out.append(
                    SpikeSnippet(
                        timestamp=snip.timestamp,
                        channel_index=ch,
                        waveform_uv=snip.waveform_uv,
                        unit_id=int(uids[i]),
                        feature_coords=None if coords is None else coords[i],
                    )
                )
            model.add_batch(features)
        for ch in sorted(self._models):
            if self._models[ch].pending:
                self._models[ch].request_fit(_FIT_EXECUTOR)
                break
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        return []

    def reset(self) -> None:
        self._models.clear()
        self._detector.reset()


@register_sorter
class OnlineKMeansSorter(OnlineGMMSorter):
    name = "online_kmeans"
    display_name = "PCA + K-means（在线）"
    cluster_method = "kmeans"


@register_sorter
class OnlineBayesSorter(OnlineGMMSorter):
    name = "online_bayes"
    display_name = "PCA + Bayesian EM（在线）"
    cluster_method = "bayes"


class _OnlineSpatialBase(SpatialMultiChannelSorter):
    supports_multichannel = True
    cluster_method = "gmm"

    def __init__(self, max_units: int = 4, **kwargs) -> None:
        kwargs.setdefault("max_units", max_units)
        super().__init__(**kwargs)
        self._group_models: dict[int, _RollingModel] = {}

    @property
    def is_calibrated(self) -> bool:
        return any(m.ready for m in self._group_models.values())

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        return []

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        extracted = self._extract_group_events(block, self._detector)
        out: list[SpikeSnippet] = []
        for gid, (winners, feats) in extracted.items():
            model = self._group_models.get(gid)
            if model is None:
                model = _RollingModel(self.cluster_method, self._max_units_per_group)
                self._group_models[gid] = model
            for snip, feat in zip(winners, feats):
                uid, coords = model.predict(feat)
                out.append(
                    SpikeSnippet(
                        timestamp=snip.timestamp,
                        channel_index=snip.channel_index,
                        waveform_uv=snip.waveform_uv,
                        unit_id=uid,
                        feature_coords=coords,
                    )
                )
                model.add(feat)
        for gid in sorted(self._group_models):
            if self._group_models[gid].pending:
                self._group_models[gid].request_fit(_FIT_EXECUTOR)
                break
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        return []

    def reset(self) -> None:
        self._group_models.clear()
        self._detector.reset()


@register_sorter
class OnlineGMMSpatialSorter(_OnlineSpatialBase):
    name = "online_gmm_multichannel"
    display_name = "PCA + GMM（在线）"
    cluster_method = "gmm"


@register_sorter
class OnlineKMeansSpatialSorter(_OnlineSpatialBase):
    name = "online_kmeans_multichannel"
    display_name = "PCA + K-means（在线）"
    cluster_method = "kmeans"


@register_sorter
class OnlineBayesSpatialSorter(_OnlineSpatialBase):
    name = "online_bayes_multichannel"
    display_name = "PCA + Bayesian EM（在线）"
    cluster_method = "bayes"
