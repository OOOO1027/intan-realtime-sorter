"""校准期聚类策略：GMM / K-means / Bayesian EM（变分贝叶斯高斯混合）。

三种策略都接收 PCA（或 SVD）投影后的特征与原始波形，返回每个校准片段的簇标签；
标签仅用于建模板，在线阶段仍然只做向量化的最近模板匹配。
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import BayesianGaussianMixture

from .online_sorter import _select_gmm_labels, merge_similar_clusters

CLUSTER_METHODS: tuple[str, ...] = ("gmm", "kmeans", "bayes")

# K-means 的轮廓系数低于该值时视为“只有一个单元”，避免把噪声硬拆成多类
_KMEANS_MIN_SILHOUETTE = 0.30


def _merge_small_clusters(
    labels: np.ndarray,
    features: np.ndarray,
    min_cluster_size: int,
) -> np.ndarray:
    """把样本数不足的簇并入最近的“大簇”；若没有大簇则全部归为 0。"""
    labels = labels.astype(np.int32, copy=True)
    unique, counts = np.unique(labels, return_counts=True)
    big = {int(lbl) for lbl, cnt in zip(unique, counts) if int(cnt) >= min_cluster_size}
    if not big:
        return np.zeros_like(labels)

    centers = {
        int(lbl): np.mean(features[labels == lbl], axis=0).astype(np.float32)
        for lbl in big
    }

    for lbl in unique.tolist():
        if int(lbl) in big:
            continue
        rows = np.nonzero(labels == int(lbl))[0]
        if rows.size == 0:
            continue
        centroid = np.mean(features[rows], axis=0).astype(np.float32)
        nearest = min(
            big,
            key=lambda big_lbl: float(np.linalg.norm(centroid - centers[big_lbl])),
        )
        labels[rows] = nearest
    return labels


def _select_kmeans_labels(
    projected64: np.ndarray,
    waveforms: np.ndarray,
    max_units: int,
    random_state: int = 42,
) -> np.ndarray:
    """在 1…max_units 中按轮廓系数选择 K-means 的 K，再合并相似子簇。"""
    n_samples = waveforms.shape[0]
    min_cluster_size = max(8, int(0.10 * n_samples))
    max_k = min(max_units, max(1, n_samples // max(8, min_cluster_size)))
    if max_k < 2:
        return np.zeros(n_samples, dtype=np.int32)

    features = np.asarray(projected64, dtype=np.float64)
    best_labels: np.ndarray | None = None
    best_score = -1.0
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        try:
            labels = kmeans.fit_predict(features)
        except ValueError:
            continue
        counts = np.bincount(labels, minlength=k)
        if int(counts.min()) < min_cluster_size:
            continue
        try:
            score = float(silhouette_score(features, labels))
        except ValueError:
            continue
        if score > best_score:
            best_score = score
            best_labels = labels

    if best_labels is None or best_score < _KMEANS_MIN_SILHOUETTE:
        return np.zeros(n_samples, dtype=np.int32)
    return merge_similar_clusters(best_labels, waveforms)


def _select_bayesian_labels(
    projected64: np.ndarray,
    waveforms: np.ndarray,
    max_units: int,
    random_state: int = 42,
) -> np.ndarray:
    """Dirichlet 过程先验的变分贝叶斯 GMM（贝叶斯 EM），自动裁剪多余分量。"""
    n_samples = waveforms.shape[0]
    min_cluster_size = max(8, int(0.10 * n_samples))
    max_k = min(max_units, max(1, n_samples // max(8, min_cluster_size)))
    if max_k < 1:
        return np.zeros(n_samples, dtype=np.int32)

    features = np.asarray(projected64, dtype=np.float64)
    model = BayesianGaussianMixture(
        n_components=max_k,
        covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=1e-2,
        max_iter=300,
        reg_covar=1e-2,
        random_state=random_state,
    )
    try:
        model.fit(features)
        labels = model.predict(features)
    except ValueError:
        return np.zeros(n_samples, dtype=np.int32)

    labels = _merge_small_clusters(labels, features, min_cluster_size)
    if len(set(int(x) for x in labels.tolist())) <= 1:
        return np.zeros(n_samples, dtype=np.int32)
    return merge_similar_clusters(labels, waveforms)


def select_cluster_labels(
    method: str,
    projected64: np.ndarray,
    waveforms: np.ndarray,
    max_units: int = 4,
    random_state: int = 42,
) -> np.ndarray:
    """按聚类策略返回校准片段的簇标签（0 起连续编号）。"""
    if method not in CLUSTER_METHODS:
        raise ValueError(
            f"不支持的聚类策略 {method!r}，可选：{', '.join(CLUSTER_METHODS)}"
        )
    if method == "kmeans":
        return _select_kmeans_labels(projected64, waveforms, max_units, random_state)
    if method == "bayes":
        return _select_bayesian_labels(projected64, waveforms, max_units, random_state)
    return _select_gmm_labels(projected64, waveforms, max_units, random_state)
