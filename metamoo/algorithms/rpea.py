"""Reference point evolutionary algorithm (Liu et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


def gaps(f):
    gap = np.zeros_like(f, dtype=float)
    for j, col in enumerate(normalize(f).T):
        order = np.argsort(col, kind="stable")
        gap[order[[0, -1]], j] = np.inf
        gap[order[1:-1], j] = col[order[2:]] - col[order[:-2]]
    return gap


def distances(f, r):
    span = np.ptp(f, axis=0)
    return ((f[:, None, :] - r) / np.where(span > 0, span, 1)).max(2) / f.shape[1]


def match(d, size):
    """Take a closest available pair, reusing targets in rounds."""
    selected = []
    work = d.copy()
    for k in range(size):
        if k and k % d.shape[1] == 0:
            work = d.copy()
            work[selected] = np.inf
        i, j = np.unravel_index(work.argmin(), work.shape)
        selected.append(i)
        work[i] = np.inf
        work[:, j] = np.inf
    return selected


class RPEA(GeneticOptimizer):
    """Shifted references from per-objective crowding."""

    def __init__(self, epoch, pop_size, *, alpha=0.4, delta=0.1, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < alpha <= 1 or not 0 <= delta < np.inf:
            raise ValueError("Use alpha in (0,1] and a nonnegative finite delta")
        self.alpha, self.delta = alpha, delta

    def targets(self, f):
        front = f[front_indices(f, 1)[0]]
        shift = np.diag(np.ptp(self.pop.get_costs(), axis=0) * self.delta)
        count = int(np.ceil(self.alpha * self.pop_size))
        order = np.argsort(-gaps(front), axis=0, kind="stable")[:count]
        r = np.vstack([front[idx] - step for idx, step in zip(order.T, shift)])
        r = r[front_indices(r, 1)[0]]
        return r[np.argsort(-gaps(r).sum(1), kind="stable")[: self.pop_size]]

    def post_initialization_hook(self):
        self.references = self.targets(self.pop.get_costs())

    def evolve(self, epoch):
        score = distances(self.pop.get_costs(), self.references).min(1)
        parents = tournaments(self.generator, score, 2 * self.pop_size)
        pool = Population(self.pop.agents + self.children(*parents.reshape(2, -1)))
        f = pool.get_costs()
        self.references = self.targets(f)
        self.pop = Population([pool.agents[i] for i in match(distances(f, self.references), self.pop_size)])
