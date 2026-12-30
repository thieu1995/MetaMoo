"""Clustering-based adaptive MOEA (Hua et al.)."""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist

from metamoo.algorithms._split import SplitFrontGA
from metamoo.utils.selection import normalize


def references(x, size):
    ids = np.r_[x.argmin(0), x.argmax(0)]
    extremes = np.unique(x[ids], axis=0)
    k = size - len(extremes)
    if k <= 0:
        return extremes[:size]
    labels = cut_tree(linkage(x, method="ward"), n_clusters=k).ravel()
    centers = [x[labels == j].mean(0) for j in np.unique(labels)]
    return np.vstack((centers, extremes))


class CAMOEA(SplitFrontGA):
    """Protect representatives and fill gaps from dense clusters."""

    def split(self, f, accepted, size):
        x = normalize(f[accepted:])
        d = cdist(x, references(x, size))
        label = d.argmin(1)
        priority = np.full(len(x), 2)
        for j in np.unique(label):
            ids = np.flatnonzero(label == j)
            if len(ids) > 3:
                priority[ids] = 1
            priority[ids[d[ids, j].argmin()]] = 0
        return accepted + np.lexsort((self.generator.random(len(x)), priority))[:size]
