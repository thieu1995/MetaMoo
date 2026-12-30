"""Bidirectional coevolution for constrained optimization."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices, rank_agents
from metamoo.utils.selection import normalize, unit


def angle_density(scaled):
    lines = unit(scaled)
    cosine = np.dot(lines, lines.T)
    np.fill_diagonal(cosine, -np.inf)
    k = min(len(lines) - 1, int(np.sqrt(len(lines))))
    return np.arccos(np.clip(np.partition(-cosine, k - 1, axis=1)[:, k - 1] * -1, -1, 1))


def truncate_by_distance(agents, size):
    fronts = rank_agents(agents, size)
    selected = [i for f in fronts[:-1] for i in f]
    last = np.array(fronts[-1])
    values = normalize(np.array([a.costs for a in agents]))[last]
    d = cdist(values, values)
    np.fill_diagonal(d, np.inf)
    keep = SPEA2.survivors(np.zeros(len(last)), d, size - len(selected))
    return Population([agents[i] for i in selected + last[keep].tolist()])


class BiCo(GeneticOptimizer):
    """Constrained main population and an external infeasible archive."""

    def post_initialization_hook(self):
        self.infeasible = []

    def update_infeasible(self, pool):
        x = np.array([a.costs for a in pool])
        cv = np.array([a.cv for a in pool])
        front = np.asarray(front_indices(np.column_stack((x, cv)), 1)[0])
        ids = front[cv[front] > 0]
        if len(ids) > self.pop_size:
            lines = unit(1 - normalize(x[ids]))
            cosine = np.dot(lines, lines.T)
            np.fill_diagonal(cosine, -np.inf)
            active = np.arange(len(ids))
            while len(active) > self.pop_size:
                d = cosine[np.ix_(active, active)]
                a, b = np.unravel_index(d.argmax(), d.shape)
                va, vb = cv[ids[active[[a, b]]]]
                remove = a if va > vb or (va == vb and self.generator.random() < 0.5) else b
                active = np.delete(active, remove)
            ids = ids[active]
        self.infeasible = [pool[i] for i in ids]

    def mating(self):
        n = self.pop_size
        pool = self.pop.agents + self.infeasible
        if len(self.infeasible) < n:
            return pool, self.generator.integers(len(pool), size=(n, 2))
        cv = np.array([p.cv for p in pool])
        x = normalize(np.array([p.costs for p in pool]))
        density = np.r_[angle_density(x[:n]), angle_density(x[n:])]
        a, b, c, d = self.generator.integers(n, size=(4, n))
        b += n
        d += n
        first = np.where(cv[a] <= cv[b], a, b)
        second = np.where(density[c] >= density[d], c, d)
        return pool, np.column_stack((first, second))

    def evolve(self, epoch):
        pool, pairs = self.mating()
        children = [self.offspring([pool[i], pool[j]]) for i, j in pairs]
        self.update_infeasible(pool + children)
        self.pop = truncate_by_distance(self.pop.agents + children, self.pop_size)
