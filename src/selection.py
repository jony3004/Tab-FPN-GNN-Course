"""Context-selection baselines: compress m training rows to r context rows.

All selectors take (X_train, y_train, r, seed) and return (X_ctx, y_ctx).
Class budgets are allocated proportionally to class frequency (largest
remainder), with at least one row per class, capped by class size.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def allocate_per_class(y: np.ndarray, r: int) -> dict[int, int]:
    """Split budget r across classes proportionally (>=1 each, <= class size).

    Largest-remainder allocation: floor the proportional shares, then hand out
    the leftover budget to the classes with the largest fractional parts,
    skipping any class already at its size cap.
    """
    classes, counts = np.unique(y, return_counts=True)
    raw = r * counts / len(y)
    alloc = np.clip(np.floor(raw).astype(int), 1, counts)

    leftover = min(r, counts.sum()) - alloc.sum()
    # Classes that can still take a row, largest fractional remainder first.
    order = [c for c in np.argsort(-(raw - np.floor(raw))) if alloc[c] < counts[c]]
    while leftover > 0 and order:
        for c in list(order):
            if leftover == 0:
                break
            alloc[c] += 1
            leftover -= 1
            if alloc[c] == counts[c]:
                order.remove(c)
    return dict(zip(classes.tolist(), alloc.tolist()))


def select_full(X, y, r=None, seed=0):
    """Upper bound: the full context."""
    return X, y


def select_random(X, y, r, seed=0):
    """Class-stratified random subsample of r rows."""
    rng = np.random.default_rng(seed)
    alloc = allocate_per_class(y, r)
    idx = []
    for c, k in alloc.items():
        c_idx = np.flatnonzero(y == c)
        idx.append(rng.choice(c_idx, size=k, replace=False))
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def _kmeans_per_class(X, y, r, seed):
    """Run per-class k-means on standardized features.

    Yields (class, centroids_std, X_c_std, c_idx, scaler) per class.
    """
    scaler = StandardScaler().fit(X)
    X_std = scaler.transform(X)
    alloc = allocate_per_class(y, r)
    for c, k in alloc.items():
        c_idx = np.flatnonzero(y == c)
        X_c = X_std[c_idx]
        if k >= len(c_idx):
            yield c, X_c, X_c, c_idx, scaler
            continue
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_c)
        yield c, km.cluster_centers_, X_c, c_idx, scaler


def select_kmeans_centroid(X, y, r, seed=0):
    """Per-class k-means; context rows are the (synthetic) centroids."""
    Xs, ys = [], []
    for c, centers, _X_c, _c_idx, scaler in _kmeans_per_class(X, y, r, seed):
        Xs.append(scaler.inverse_transform(centers))
        ys.append(np.full(len(centers), c))
    return np.concatenate(Xs), np.concatenate(ys)


def select_kmeans_medoid(X, y, r, seed=0):
    """Per-class k-means; context rows are the real rows nearest each centroid."""
    idx = []
    for c, centers, X_c, c_idx, _scaler in _kmeans_per_class(X, y, r, seed):
        d = ((X_c[None, :, :] - centers[:, None, :]) ** 2).sum(-1)  # [k, n_c]
        nearest = np.unique(d.argmin(axis=1))
        idx.append(c_idx[nearest])
    idx = np.concatenate(idx)
    return X[idx], y[idx]


SELECTORS = {
    "full": select_full,
    "random": select_random,
    "kmeans_centroid": select_kmeans_centroid,
    "kmeans_medoid": select_kmeans_medoid,
}
