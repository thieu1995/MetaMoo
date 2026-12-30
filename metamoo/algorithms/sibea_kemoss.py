"""Greedy k-EMOSS objective reduction for SIBEA."""

import numpy as np

from metamoo.algorithms.sibea import SIBEA


def objective_subset(values, k):
    """Minimize the maximum full-space error among retained weak orderings."""
    n, m = values.shape
    if not 1 <= k <= m:
        raise ValueError("k must be between one and the number of objectives")
    gap = np.zeros((n, n))
    for col in values.T:
        gap = np.maximum(gap, col[:, None] - col)
    active = np.ones((n, n), bool)
    remaining = list(range(m))
    selected = []

    def error(j):
        x = values[:, j]
        return gap[active & (x[:, None] <= x)].max()

    for _ in range(k):
        j = min(remaining, key=error)
        selected.append(j)
        remaining.remove(j)
        active &= values[:, j, None] <= values[:, j]
    return np.array(selected)


class SIBEAkEMOSS(SIBEA):
    """Run hypervolume selection on a periodically updated subset of costs."""

    def __init__(self, epoch, pop_size, *, k=2, period=5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(i, int) and i > 0 for i in (k, period)):
            raise ValueError("k and period must be positive integers")
        self.k, self.period = k, period

    def pre_evolve_hook(self, epoch):
        if (epoch - 1) % self.period == 0:
            self.objective_set = objective_subset(self.pop.get_costs(), self.k)

    def select(self, x):
        return super().select(x[:, self.objective_set])
