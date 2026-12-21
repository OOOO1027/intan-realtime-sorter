"""在线增量分选：PCA 特征空间 + GMM / K-means / Bayesian EM，无需校准模板。

每个通道（多通道模式为每个电极组）维护一个滚动窗口，模型随数据持续更新；
Spike 一到就用当前模型分类，模型未就绪时输出 unit 0，不存在单独的“校准阶段”。
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter
from .decision import Decision
from .online_sorter import _StreamingBlockDetector
from .registry import register_sorter
from .spatial_sorter import SpatialMultiChannelSorter

_WINDOW = 192
_MIN_SAMPLES = 16
_REFIT_EVERY = 96
_PCA_DIM = 3
_CONFIDENCE = 0.55


class FitProgress(NamedTuple):
    """Completed and requested fits for the current analysis segment."""

    initial_done: int
    initial_total: int
    refit_done: int
    refit_total: int
    pending: int
    failed: int


class _OnlineFits:
    """One worker, one outstanding request bit per model, round-robin dispatch."""

    fit_on_peak_count = False
    learning_parameters = {
        "window": _WINDOW, "min_samples": _MIN_SAMPLES, "refit_every": _REFIT_EVERY,
        "pca_dim": _PCA_DIM, "confidence": _CONFIDENCE,
    }

    def _init_fits(self, models: dict[int, _RollingModel]) -> None:
        self._fit_models = models
        self._fit_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._draining = False
        self._cursor = self._generation = 0
        self._done = [0, 0]
        self._requested = [0, 0]
        self._failed = 0

    def fit_progress(self) -> FitProgress:
        """Report initial and repeat work independently, including waiting models."""
        with self._fit_lock:
            a, b = self._requested
            x, y = self._done
            return FitProgress(x, a, y, b, a + b - x - y - self._failed, self._failed)

    @property
    def is_calibrated(self) -> bool:
        """Check a stable set of models without nesting locks during the scan."""
        with self._fit_lock:
            models = tuple(self._fit_models.values())
        return any(m.ready for m in models)

    def _model_for(self, key: int, max_units: int) -> _RollingModel:
        with self._fit_lock:
            model = self._fit_models.get(key)
            if model is None:
                model = _RollingModel(self.cluster_method, max_units)
                self._fit_models[key] = model
            return model

    def _learn(self, key: int, model: _RollingModel, feature: np.ndarray) -> None:
        # 读文件时按峰数同步生效，保持不同回放速度的标签一致。
        with self._fit_lock:
            if self._fit_models.get(key) is not model:
                return
            if model.add(feature):
                # 初拟合发布后才把后续请求计为重拟合。旧段在途任务可能已取消。
                kind = int(model.ready)
                self._requested[kind] += 1
            elif self.fit_on_peak_count or self._draining or not model.pending:
                return
            if not self.fit_on_peak_count:
                if not self._draining:
                    if self._executor is None:
                        self._executor = ThreadPoolExecutor(
                            max_workers=1, thread_name_prefix="online-fit"
                        )
                    self._draining = True
                    self._executor.submit(self._drain)
                return
        success = model.fit()
        with self._fit_lock:
            self._done[kind] += success
            self._failed += not success

    def _next_fit(self) -> _RollingModel | None:
        # 只在取任务时复制当前引用，不提前为排队的每道复制 192 个特征。
        models = list(self._fit_models.values())
        for _ in range(len(models)):
            self._cursor %= len(models)
            model = models[self._cursor]
            self._cursor += 1
            if model.pending:
                return model
        return None

    def _drain(self) -> None:
        while True:
            with self._fit_lock:
                model = None
                try:
                    model = self._next_fit()
                except Exception:
                    logging.getLogger(__name__).exception("在线拟合取任务失败")
                    return
                finally:
                    # 查空和交还派发权必须在同一次持锁中完成，避免漏掉刚到的请求。
                    if model is None:
                        self._draining = False
                if model is None:
                    return
                generation = self._generation
                kind = int(model.ready)
                try:
                    args = model.take_fit()
                except Exception:
                    logging.getLogger(__name__).exception("在线拟合取快照失败")
                    model._pending = model._inflight = False
                    self._failed += 1
                    continue
            try:
                result = model._fit_snapshot(*args)
            except Exception:
                logging.getLogger(__name__).exception("在线拟合失败")
                result = None
            with self._fit_lock:
                model._inflight = False
                if generation == self._generation:
                    try:
                        success = model._apply_fit(result)
                    except Exception:
                        logging.getLogger(__name__).exception("在线拟合发布失败")
                        success = False
                    if success and kind == 0 and model.pending:
                        self._requested[0] -= 1
                        self._requested[1] += 1
                    self._done[kind] += success
                    self._failed += not success

    def cancel_fits(self, *, clear: bool = False) -> None:
        """Drop queued work and invalidate an already running fit at an epoch cut."""
        with self._fit_lock:
            self._generation += 1
            self._requested = [0, 0]
            self._done = [0, 0]
            self._failed = 0
            for model in self._fit_models.values():
                model._pending = False
            if clear:
                self._fit_models.clear()

    def close(self) -> None:
        """Join this sorter's worker after dispatch has stopped."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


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

    def add(self, feature: np.ndarray) -> bool:
        """Return true only when the model first becomes due."""
        with self._lock:
            self._buffer.append(np.asarray(feature, dtype=np.float32).ravel())
            self._since_fit += 1
            if (
                not self._pending
                and len(self._buffer) >= self.min_samples
                and (
                    (self._model is None and not self._inflight)
                    or self._since_fit >= self.refit_every
                )
            ):
                self._pending = True
                return True
            return False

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
                uid: np.asarray(raw_centers[lbl], dtype=np.float32) for lbl, uid in comp_uid.items()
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

    def take_fit(self) -> tuple[np.ndarray, dict[int, np.ndarray], int]:
        """Detach the latest window when the worker is ready to fit it."""
        with self._lock:
            self._pending = False
            self._inflight = True
            self._since_fit = 0
            return (
                np.asarray(self._buffer, dtype=np.float32),
                dict(self._unit_centers),
                self._next_uid,
            )

    def fit(self) -> bool:
        """Apply a synchronous replay fit at its exact peak boundary."""
        try:
            return self._apply_fit(self._fit_snapshot(*self.take_fit()))
        finally:
            self._inflight = False

    def predict(self, feature: np.ndarray) -> tuple[int, np.ndarray | None, str]:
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
            return 0, None, "学习中"
        vec = np.asarray(feature, dtype=np.float32).ravel()
        if vec.shape[0] != pca_mean.shape[0]:
            return 0, None, "特征维度不符"
        projected = ((vec - pca_mean) @ pca_components.T).astype(np.float32)

        if self.method == "kmeans":
            if centers is None:
                return 0, projected, "学习中"
            dists = np.linalg.norm(centers - projected[None, :], axis=1)
            idx = int(np.argmin(dists))
            if float(dists[idx]) > reject:
                return 0, projected, "距离过大"
            return int(comp_uid.get(idx, 0)), projected, "" if comp_uid.get(idx) else "无有效组"

        if means is None or variances is None or weights is None:
            return 0, projected, "学习中"
        var = np.maximum(variances, np.float32(1e-6))
        logp = -0.5 * np.sum(
            (projected[None, :] - means) ** 2 / var + np.log(2.0 * np.pi * var), axis=1
        ) + np.log(np.maximum(weights, np.float32(1e-12)))
        logp = logp - np.max(logp)
        proba = np.exp(logp)
        proba /= np.sum(proba)
        idx = int(np.argmax(proba))
        if float(proba[idx]) < self.confidence:
            return 0, projected, "置信度低"
        return int(comp_uid.get(idx, 0)), projected, "" if comp_uid.get(idx) else "无有效组"


class _OnlineSorterBase(_OnlineFits, BaseSpikeSorter):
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
        self._init_fits(self._models)

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        raw, _, _ = self._detector.process_block(block, thresholds_uv=self._thresholds_uv)
        out: list[SpikeSnippet] = []
        for snip in raw:
            ch = int(snip.channel_index)
            model = self._model_for(ch, self._max_units)
            uid, coords, reason = model.predict(snip.waveform_uv)
            out.append(
                Decision(
                    timestamp=snip.timestamp,
                    channel_index=ch,
                    waveform_uv=snip.waveform_uv,
                    unit_id=uid,
                    feature_coords=coords, u0_reason=reason,
                )
            )
            self._learn(ch, model, snip.waveform_uv)
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        return []

    def reset(self) -> None:
        self.cancel_fits(clear=True)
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


class _OnlineSpatialBase(_OnlineFits, SpatialMultiChannelSorter):
    supports_multichannel = True
    cluster_method = "gmm"

    def __init__(self, max_units: int = 4, **kwargs) -> None:
        kwargs.setdefault("max_units", max_units)
        super().__init__(**kwargs)
        self._group_models: dict[int, _RollingModel] = {}
        self._init_fits(self._group_models)

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        return []

    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        extracted = self._extract_group_events(block, self._detector)
        out: list[SpikeSnippet] = []
        for gid, (winners, feats) in extracted.items():
            model = self._model_for(gid, self._max_units_per_group)
            for snip, feat in zip(winners, feats):
                uid, coords, reason = model.predict(feat)
                out.append(
                    Decision(
                        timestamp=snip.timestamp,
                        channel_index=snip.channel_index,
                        waveform_uv=snip.waveform_uv,
                        unit_id=uid,
                        feature_coords=coords, u0_reason=reason,
                    )
                )
                self._learn(gid, model, feat)
        out.sort(key=lambda s: (s.timestamp, s.channel_index))
        return out

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        return []

    def reset(self) -> None:
        self.cancel_fits(clear=True)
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
