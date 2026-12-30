"""Seeded clustering with no global random state."""

import numpy as np
from scipy.spatial.distance import cdist


def kmeans(points, groups, rng, steps=50):
    """Return consecutive labels and centroids. Merge empty or repeated clusters."""
    points = np.asarray(points, float)
    if not len(points) or groups < 1:
        raise ValueError("Need at least one point and cluster")
    unique = np.unique(points, axis=0)
    centers = [unique[rng.integers(len(unique))]]
    nearest = np.full(len(unique), np.inf)
    while len(centers) < min(groups, len(unique)):
        nearest = np.minimum(nearest, np.sum((unique - centers[-1]) ** 2, axis=1))
        if nearest.sum() == 0:
            break
        centers.append(unique[rng.choice(len(unique), p=nearest / nearest.sum())])
    old = None
    for _ in range(max(1, steps)):
        labels = cdist(points, centers).argmin(axis=1)
        _, labels = np.unique(labels, return_inverse=True)
        labels = labels.ravel()
        if np.array_equal(old, labels):
            break
        old = labels
        centers = [points[labels == i].mean(axis=0) for i in range(labels.max() + 1)]
    return labels, np.asarray(centers)
