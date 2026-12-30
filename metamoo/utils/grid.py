"""Adaptive grid operations using storage proportional to the occupied cells."""

import numpy as np

from metamoo.utils.selection import normalize


def cells(costs, divisions):
    bins = np.minimum((normalize(costs) * divisions).astype(int), divisions - 1)
    labels = np.unique(bins, axis=0, return_inverse=True)[1].ravel()
    return [np.flatnonzero(labels == i) for i in range(labels.max() + 1)]


def thin(groups, size, rng):
    """Uniformly remove a random member of a maximally crowded cell."""
    groups = [list(g) for g in groups]
    counts = np.array([len(g) for g in groups])
    keep = np.ones(counts.sum(), bool)
    for _ in range(len(keep) - size):
        k = rng.choice(np.flatnonzero(counts == counts.max()))
        keep[groups[k].pop(rng.integers(counts[k]))] = False
        counts[k] -= 1
    return np.flatnonzero(keep)
