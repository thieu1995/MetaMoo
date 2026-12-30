"""Fast sampling for large-scale multi-objective optimization (Li et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles
from metamoo.utils.vectors import adapt_vectors


def references(f, progress):
    count = int(np.ceil(np.sqrt(len(f))))
    w = adapt_vectors(simplex_design(f.shape[1], count), f)
    gap = angles(w, w)
    np.fill_diagonal(gap, np.inf)
    x = f - f.min(0)
    score = (1 + f.shape[1] * progress**2 * angles(x, w) / np.maximum(gap.min(0), 1e-12)) * np.linalg.norm(
        x, axis=1, keepdims=True
    )
    chosen = []
    for column in score.T:
        chosen.append(column.argmin())
        score[chosen[-1]] = np.inf
    return np.array(chosen)[f[chosen, 0].argsort()]


class FLEA(NSGA2):
    """Sample using both objective- and decision-space neighbourhoods."""

    def directions(self, x, space, ids, rank):
        labels = cdist(space, space[ids], "chebyshev").argmin(1)
        steps = []
        for j, i in enumerate(ids):
            group = np.flatnonzero(labels == j)
            if len(group) and rank[group].min() > 0:
                step = x[group[rank[group] == rank[group].min()]].mean(0) - x[i]
            else:
                bound = self.problem.lb if self.generator.random() < 0.5 else self.problem.ub
                step = (bound - x[i]) / x.shape[1]
            steps.append(step)
        return np.array(steps)

    def evolve(self, epoch):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        n, rng = self.pop_size, self.generator
        progress = epoch / (self.epoch + 1)
        ids = references(f, progress)
        ranks = np.empty(n, int)
        for r, row in enumerate(rank_agents(self.pop.agents)):
            ranks[row] = r
        local = min(n, 2 * len(ids) * int(np.ceil(np.floor(10 * progress) * n / (20 * len(ids)))))
        trials = []
        for space in [f, x]:
            delta = self.directions(x, space, ids, ranks)
            j = np.arange(local // 2) % len(ids)
            trials.extend(x[ids[j]] + rng.normal(size=(len(j), 1)) * delta[j])
        left = n - len(trials)
        a, b = rng.choice(ids, (2, left))
        trials.extend(x[a] + rng.normal(size=(left, 1)) * (x[a] - x[b]))
        pool = self.pop.agents + self.make_agents(trials)
        self.pop = Population(self.survivors(pool, rank_agents(pool, n)))
