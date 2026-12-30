"""IGD-based many-objective optimization (Sun, Yen and Yi)."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design


def proximity(f, refs):
    """Signed Euclidean or one-sided distances depending on dominance."""
    diff = f[:, None, :] - refs
    better = (diff < 0).any(axis=2)
    worse = (diff > 0).any(axis=2)
    rank = np.where((better & ~worse).any(1), 1, np.where((worse & ~better).any(1), 3, 2))
    d = np.linalg.norm(diff, axis=2)
    d[rank == 1] *= -1
    d[rank == 2] = np.linalg.norm(np.maximum(diff[rank == 2], 0), axis=2)
    return rank, d


def assignment(distance, targets):
    """Return one distinct solution per target, minimizing the joint distance."""
    return linear_sum_assignment(distance[:, targets].T)[1]


class MaOEAIGD(GeneticOptimizer):
    """Use decomposition-based nadir point estimation before the main GA."""

    def __init__(self, epoch, pop_size, *, dnpe=10, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(dnpe, int) or dnpe < 1:
            raise ValueError("dnpe must be a positive integer")
        self.dnpe = dnpe

    def post_initialization_hook(self):
        initial = self.pop
        extremes = []
        for j in range(self.problem.n_objs):
            self.pop = initial
            for _ in range(self.dnpe):
                pool = Population(self.pop.agents + self.children(*self.pairs(self.pop_size)))
                f = pool.get_costs()
                fitness = np.abs(f[:, j]) + 100 * (np.delete(f, j, axis=1) ** 2).sum(1)
                order = np.lexsort((fitness, pool.get_cv()))
                self.pop = Population([pool.agents[i] for i in order[: self.pop_size]])
            extremes.append(self.pop.agents[0].costs)
        self.extremes = np.array(extremes)
        ideal = self.extremes.min(0)
        self.references = ideal + simplex_design(self.problem.n_objs, self.pop_size) * (
            self.extremes.diagonal() - ideal
        )
        self.initialization()

    def evolve(self, epoch):
        rank, d = proximity(self.pop.get_costs(), self.references)
        order = np.lexsort((d.min(1), rank, self.pop.get_cv()))
        a, b = self.pairs(2 * self.pop_size)
        parents = order[np.minimum(a, b)]
        pool = Population(self.pop.agents + self.children(*np.split(parents, 2)))
        rank, d = proximity(pool.get_costs(), self.references)
        cv = pool.get_cv()
        order = np.lexsort((rank, cv))
        edge = order[self.pop_size - 1]
        ties = (rank == rank[edge]) & (cv == cv[edge])
        keep = order[: self.pop_size]
        keep = keep[~ties[keep]]
        targets = self.generator.choice(len(self.references), self.pop_size - len(keep), replace=False)
        add = np.flatnonzero(ties)[assignment(d[ties], targets)]
        self.pop = Population([pool.agents[i] for i in np.r_[keep, add]])
