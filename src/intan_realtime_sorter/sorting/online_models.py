"""在线增量分选：PCA 特征空间 + GMM / K-means / Bayesian EM，无需校准模板。

每个通道（多通道模式为每个电极组）维护一个滚动窗口，模型随数据持续更新；
Spike 一到就用当前模型分类，模型未就绪时输出 unit 0，不存在单独的“校准阶段”。
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import digamma
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter
from .online_sorter import _StreamingBlockDetector, _Thresholds, merge_similar_clusters
from .registry import register_sorter
from .spatial_sorter import SpatialMultiChannelSorter

_WINDOW = 192
_MIN_SAMPLES = 16
_REFIT_EVERY = 96
_PCA_DIM = 3
_CONFIDENCE = 0.55

_FIT_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="online-fit")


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
        waveform_len: int | None = None,
    ) -> None:
        self.method = method
        self.max_units = max(1, int(max_units))
        self.window = int(window)
        self.min_samples = int(min_samples)
        self.refit_every = int(refit_every)
        self.confidence = float(confidence)

        self.waveform_len = waveform_len
        self._lock = threading.RLock()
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
        self._log_bias: np.ndarray | None = None
        self._comp_uid: dict[int, int] = {}
        self._unit_centers: dict[int, np.ndarray] = {}
        self._history: dict[int, np.ndarray] = {}
        self._summary: dict[int, tuple[int, float]] = {}
        self._max_norm = 0.0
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
                self._model is None
                or self._since_fit >= self.refit_every
                or len(self._buffer) == 48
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
                n_components=min(self.max_units, max(1, n // 8)),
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
        previous_axes: np.ndarray | None,
    ) -> dict | None:
        n_comp = min(_PCA_DIM, features.shape[1], features.shape[0])
        try:
            pca = PCA(n_components=n_comp, random_state=0).fit(features)
            if (
                isinstance(previous_axes, np.ndarray)
                and previous_axes.shape == pca.components_.shape
            ):
                flipped = (previous_axes * pca.components_).sum(axis=1) < 0
                pca.components_[flipped] *= -1
            projected = pca.transform(features).astype(np.float32)
            model, labels, centers = self._cluster(projected)
        except ValueError:
            return None

        # 限制形状差异，避免同一谷深但峰形不同的分量在后验相加前被合并。
        merged = merge_similar_clusters(
            labels, features[:, : self.waveform_len], max_lag=1,
            cosine_threshold=0.97, min_amp_ratio=0.78,
        )
        prototypes = {}
        stats = {}
        for label in np.unique(merged):
            group = features[merged == label]
            if len(group) < max(6, 0.08 * len(features)):
                continue
            mean = group.mean(axis=0)
            waves = group[:, : self.waveform_len]
            wave = mean[: self.waveform_len]
            noise = float(np.median(np.abs(waves - wave)) / 0.6745)
            snr = float(np.ptp(wave)) / (2 * max(noise, 1.0e-6))
            # 过阈噪声也有对齐的谷，但谷以外缺少可重复形态。
            coherence = np.linalg.norm(wave) / max(
                float(np.median(np.linalg.norm(waves, axis=1))), 1e-6
            )
            if snr < 3.0 or (coherence < 0.85 and snr < 3.5):
                continue
            prototypes[label] = mean
            stats[label] = (len(group), snr)
        order = sorted(prototypes, key=lambda k: float(prototypes[k][: self.waveform_len].min()))
        assignment = {}
        if prev_centers and order:
            old = list(prev_centers)
            a = np.stack([prototypes[k] for k in order])
            b = np.stack(list(prev_centers.values()))
            na = np.maximum(np.linalg.norm(a, axis=1)[:, None], 1e-6)
            nb = np.maximum(np.linalg.norm(b, axis=1), 1e-6)
            score = (a @ b.T) / (na * nb) * np.minimum(na / nb, nb / na)
            rows, cols = linear_sum_assignment(score, maximize=True)
            assignment = {order[i]: old[j] for i, j in zip(rows, cols) if score[i, j] >= 0.65}
        free = sorted(
            set(range(1, self.max_units + 1)) - set(assignment.values()),
            key=lambda uid: (uid in prev_centers, uid),
        )
        for k in order:
            if k not in assignment:
                assignment[k] = free.pop(0)
        comp_uid = {int(c): assignment[k] for c, k in zip(labels, merged) if k in assignment}
        active = {uid: prototypes[k] for k, uid in assignment.items()}
        reject = 1.0
        if self.method == "kmeans":
            d = np.linalg.norm(projected - centers[labels], axis=1)
            reject = max(2.5 * float(np.median(d)), 1e-3)
            means, variances, weights = centers, None, None
        else:
            reject = self.confidence
            means = np.asarray(model.means_, dtype=np.float32)
            variances = np.asarray(model.covariances_, dtype=np.float32)
            weights = np.log(np.maximum(model.weights_, 1e-30))
            if self.method == "bayes":
                # 预计算变分后验与输入无关的项，包含棒折断先验和精度期望。
                a, b = model.weight_concentration_
                total = digamma(a + b)
                df = model.degrees_of_freedom_
                weights = digamma(a) - total + np.r_[0, np.cumsum(digamma(b) - total)[:-1]]
                log_det = np.sum(digamma((df - np.arange(n_comp)[:, None]) / 2), axis=0)
                weights += 0.5 * (log_det - n_comp * (np.log(df) + 1 / model.mean_precision_))
            weights = weights - 0.5 * np.log(variances).sum(axis=1)

        return {
            "n": len(features),
            "pca": pca,
            "pca_mean": pca.mean_.astype(np.float32),
            "pca_components": pca.components_.astype(np.float32),
            "model": model,
            "centers": centers,
            "means": means,
            "variances": variances,
            "weights": weights,
            "comp_uid": comp_uid,
            "unit_centers": active,
            "summary": {uid: stats[k] for k, uid in assignment.items()},
            "max_norm": float(np.percentile(np.linalg.norm(features, axis=1), 99)) * 2.0,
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
            self._log_bias = fit["weights"]
            self._comp_uid = fit["comp_uid"]
            self._unit_centers = fit["unit_centers"]
            self._history.update(self._unit_centers)
            self._summary = fit["summary"]
            self._max_norm = fit["max_norm"]
            self._pending = self._since_fit >= self.refit_every or (
                len(self._buffer) >= 48 and fit["n"] < 48
            )
            self._reject_radius = fit["reject"]
        return True

    def fit(self) -> bool:
        with self._lock:
            if self._inflight or len(self._buffer) < self.min_samples:
                return False
            self._inflight = True
            snapshot = np.stack(self._buffer)
            self._pending = False
            self._since_fit = 0
            prev = dict(self._history)
            axes = self._pca_components
        try:
            return self._apply_fit(self._fit_snapshot(snapshot, prev, axes))
        finally:
            with self._lock:
                self._inflight = False

    def templates(self, channel: int, width: int) -> list[UnitTemplate]:
        """Copy the active rolling means and their residual SNR."""
        with self._lock:
            return [
                UnitTemplate(
                    channel,
                    uid,
                    w[:width].copy(),
                    extra={
                        "is_online_mean": True,
                        "n_spikes": self._summary[uid][0],
                        "snr": self._summary[uid][1],
                    },
                )
                for uid, w in self._unit_centers.items()
            ]

    def request_fit(
        self, executor: ThreadPoolExecutor, slots: threading.BoundedSemaphore | None = None
    ) -> None:
        with self._lock:
            if not self._pending or self._inflight:
                if slots is not None:
                    slots.release()
                return
            self._pending = False
            self._inflight = True
            snapshot = np.asarray(list(self._buffer), dtype=np.float32)
            self._since_fit = 0
            prev = dict(self._history)
            axes = self._pca_components

        def job() -> None:
            try:
                self._apply_fit(self._fit_snapshot(snapshot, prev, axes))
            finally:
                with self._lock:
                    self._inflight = False
                if slots is not None:
                    slots.release()

        executor.submit(job)

    def predict(self, feature: np.ndarray) -> tuple[int, np.ndarray | None]:
        with self._lock:
            pca_mean = self._pca_mean
            pca_components = self._pca_components
            centers = self._centers
            means = self._means
            variances = self._variances
            weights = self._log_bias
            comp_uid = self._comp_uid
            prototypes = self._unit_centers
            reject = self._reject_radius
            model = self._model
            max_norm = self._max_norm
        if model is None or pca_mean is None or pca_components is None:
            return 0, None
        vec = np.asarray(feature, dtype=np.float32).ravel()
        if vec.shape[0] != pca_mean.shape[0]:
            return 0, None
        projected = ((vec - pca_mean) @ pca_components.T).astype(np.float32)

        if np.linalg.norm(vec) > max_norm:
            return 0, projected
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
        distance2 = np.sum((projected - means) ** 2 / variances, axis=1)
        logp = weights - 0.5 * distance2
        proba = np.exp(logp - logp.max())
        proba /= proba.sum()
        # 后验只表示相对可能性，另限均方标准化距离，防止远离所有峰时仍高置信。
        scores = {}
        for idx, uid in comp_uid.items():
            if distance2[idx] <= 9 * projected.size:
                scores[uid] = scores.get(uid, 0.0) + float(proba[idx])
        best = max(scores, key=scores.get, default=0)
        if not best or scores[best] < self.confidence:
            return 0, projected
        # 固定的主峰可能不在前三个变化方向里，直接核对原始波形的极性。
        wave = vec[: self.waveform_len]
        if wave @ prototypes[best][: self.waveform_len] < 0:
            return 0, projected
        return best, projected

    def predict_spatial(
        self, feature: np.ndarray, channels: list[int], winner: int
    ) -> tuple[int, np.ndarray | None, int]:
        """Read the assignment and its primary electrode from the same fitted model."""
        with self._lock:
            uid, coords = self.predict(feature)
            if uid:
                amps = self._unit_centers[uid][self.waveform_len :]
                winner = channels[int(np.argmin(amps))]
            return uid, coords, winner


class _FitQueue:
    """Prioritize initial fits and rotate across four channel banks."""

    def __init__(self) -> None:
        self.queues = [[deque() for _ in range(4)] for _ in range(2)]
        self.queued = set()
        self.cursor = 0
        self._slots = threading.BoundedSemaphore(4)
        self._small = threading.BoundedSemaphore(1)

    def offer(self, key: int, model: _RollingModel, *, group: bool = False) -> None:
        """Distribute single channels and four-electrode groups across four banks."""
        if key not in self.queued and model.pending:
            index = -key - 1 if key < 0 else key
            bank = (index // (64 if group or key < 0 else 256)) % 4
            self.queues[int(model.ready)][bank].append((key, model))
            self.queued.add(key)

    def schedule(self) -> None:
        # 小队列单路提交，让采集循环少受两个拟合线程抢占；积压时启用第二路。
        slots = self._small if len(self.queued) < 64 else self._slots
        for _ in range(2):
            if not self.queued or not slots.acquire(blocking=False):
                return
            for banks in self.queues:
                for offset in range(4):
                    index = (self.cursor + offset) % 4
                    if banks[index]:
                        key, model = banks[index].popleft()
                        self.queued.remove(key)
                        model.request_fit(_FIT_EXECUTOR, slots)
                        self.cursor = (index + 1) % 4
                        break
                else:
                    continue
                break


class _OnlineSorterBase(_Thresholds, BaseSpikeSorter):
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
        self._reject_coincident_artifacts = False
        self._fits = _FitQueue()
        self._max_units = int(max_units if max_units_per_channel is None else max_units_per_channel)
        self._pre_samples = int(pre_samples)
        self._post_samples = int(post_samples)
        self._refractory_ms = float(refractory_ms)
        self._peak_search_window = int(peak_search_window)
        self._auto_threshold_mode = auto_threshold_mode
        self._threshold_multiplier = float(threshold_multiplier)
        self._min_abs_threshold_uv = float(min_abs_threshold_uv)
        self._sample_rate_hz = 30000.0
        self._configure_thresholds(-50.0)
        self._detector = self._make_detector()

    def _refractory_samples(self) -> int:
        return max(1, int(round(self._refractory_ms * self._sample_rate_hz / 1000.0)))

    def _make_detector(self) -> _StreamingBlockDetector:
        return _StreamingBlockDetector(
            pre_samples=self._pre_samples,
            post_samples=self._post_samples,
            refractory_samples=self._refractory_samples(),
            peak_search_window=self._peak_search_window,
            reject_coincident_artifacts=self._reject_coincident_artifacts,
        )

    def configure(
        self,
        sample_rate_hz: float,
        thresholds_uv: dict[int, float] | float = -50.0,
        probe_geometry: ProbeGeometry | None = None,
    ) -> None:
        self._sample_rate_hz = float(sample_rate_hz)
        self._configure_thresholds(thresholds_uv)
        if probe_geometry is not None:
            probe_geometry.validate()
        self._detector = self._make_detector()
        self.reset()

    def set_coincident_artifact_rejection(self, enabled: bool) -> None:
        """Toggle the detector's synchronous pulse veto."""
        self._reject_coincident_artifacts = bool(enabled)
        self._detector.reject_coincident_artifacts = bool(enabled)

    @property
    def suppressed_artifact_count(self) -> int:
        """Return the number of rejected candidate peaks."""
        return self._detector.suppressed_artifact_count

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        """Return copies of current fitted means."""
        return [
            t
            for ch, m in self._models.items()
            if channel_index in (None, ch)
            for t in m.templates(ch, self._pre_samples + self._post_samples)
        ]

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
        raw, _, _ = self._detector.process_block(
            block, thresholds_uv=self._effective(block.channel_indices)
        )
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
            self._fits.offer(ch, model)
        self._fits.schedule()
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def reset(self) -> None:
        self._models.clear()
        self._detector.reset()
        self._fits = _FitQueue()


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
        self._fits = _FitQueue()
        self._group_models: dict[int, _RollingModel] = {}

    def configure(
        self,
        sample_rate_hz: float,
        thresholds_uv: dict[int, float] | float = -50.0,
        probe_geometry: ProbeGeometry | None = None,
    ) -> None:
        """Reset rolling group identities when replacing the geometry."""
        super().configure(sample_rate_hz, thresholds_uv, probe_geometry)
        self.reset()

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
                model = _RollingModel(
                    self.cluster_method, self._max_units_per_group,
                    waveform_len=self._pre_samples + self._post_samples,
                )
                self._group_models[gid] = model
            for snip, feat in zip(winners, feats):
                uid, coords, channel = model.predict_spatial(
                    feat, self._group_channels[gid], snip.channel_index
                )
                out.append(
                    SpikeSnippet(
                        timestamp=snip.timestamp,
                        channel_index=channel,
                        waveform_uv=snip.waveform_uv,
                        unit_id=uid,
                        feature_coords=coords,
                    )
                )
                model.add(feat)
            self._fits.offer(gid, model, group=True)
        self._fits.schedule()
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        """Use the largest spatial component as the template channel."""
        result = []
        width = self._pre_samples + self._post_samples
        for gid, m in self._group_models.items():
            channels = self._group_channels[gid]
            for t in m.templates(0, width + len(channels)):
                t.channel_index = channels[int(np.argmin(t.mean_waveform_uv[width:]))]
                t.mean_waveform_uv = t.mean_waveform_uv[:width].copy()
                t.extra["group_channels"] = list(channels)
                if channel_index in (None, t.channel_index):
                    result.append(t)
        return result

    def reset(self) -> None:
        self._group_models.clear()
        self._detector.reset()
        self._fits = _FitQueue()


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
