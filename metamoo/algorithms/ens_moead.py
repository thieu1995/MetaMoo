"""Ensemble of neighborhood sizes for MOEA/D."""

from collections import deque

import numpy as np

from metamoo.algorithms.moead_dra import MOEADDRA


def selection_probabilities(wins, trials):
    ratios = np.divide(wins, trials, out=np.zeros(len(wins)), where=trials > 0)
    ratios = np.maximum(ratios, 1e-6)
    return ratios / ratios.sum()


class ENSMOEAD(MOEADDRA):
    """Assign a neighborhood size by recent replacement success."""

    def __init__(self, epoch, pop_size, *, sizes=None, learning_period=50, **kwargs):
        if sizes is None:
            sizes = np.unique(np.maximum(2, np.ceil(np.arange(1, 5) * min(100, pop_size) / 4).astype(int)))
        pool = np.asarray(sizes)
        if (
            pool.ndim != 1
            or not len(pool)
            or pool.dtype.kind not in "iu"
            or np.any((pool < 2) | (pool > pop_size))
        ):
            raise ValueError("sizes must be integer neighborhood sizes in [2, pop_size]")
        if not isinstance(learning_period, int) or learning_period < 1:
            raise ValueError("learning_period must be positive")
        self.sizes = np.unique(pool)
        self.learning_period = learning_period
        super().__init__(epoch, pop_size, n_neighbors=int(self.sizes.max()), **kwargs)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.probabilities = np.full(len(self.sizes), 1 / len(self.sizes))
        self.window = deque(maxlen=self.learning_period)

    def evolve(self, epoch):
        selected = self.generator.choice(len(self.sizes), size=self.pop_size, p=self.probabilities)
        counts = np.zeros((2, len(self.sizes)), int)
        children = []
        for i in self.subproblems(epoch):
            k = selected[i]
            local = self.neighbors[i, : self.sizes[k]]
            indices = self.generator.permutation(
                local if self.generator.random() < self.delta else self.pop_size
            )
            child = self.propose(i, indices)
            replaced = self.offer(child, indices)
            counts[0, k] += int(len(replaced) > 0)
            counts[1, k] += 1
            children.append(child)
        self.update_archive(children)
        self.window.append(counts)
        if len(self.window) == self.learning_period:
            self.probabilities = selection_probabilities(*np.sum(self.window, axis=0))
