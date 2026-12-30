"""MOEA/DD, dominance and decomposition in steady-state selection."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead import aggregate
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def deletion(values, region, cv, pbi):
    """Choose a victim while preserving isolated regions where possible."""
    counts = np.bincount(region)
    if np.any(cv > 0):
        infeasible = np.flatnonzero(cv > 0)
        shared = infeasible[counts[region[infeasible]] > 1]
        eligible = shared if len(shared) else infeasible
        return eligible[cv[eligible].argmax()]

    totals = np.bincount(region, weights=pbi)

    def crowded(labels):
        subset = labels[counts[labels] == counts[labels].max()]
        return subset[totals[subset].argmax()]

    fronts = front_indices(values)
    last = np.asarray(fronts[-1])
    if len(fronts) > 1:
        label = crowded(np.unique(region[last]))
        if counts[label] > 1:
            if len(last) == 1:
                return last[0]
            members = np.flatnonzero(region == label)
            return members[pbi[members].argmax()]
    target = crowded(np.unique(region))
    for front in reversed(fronts):
        members = np.asarray(front)[region[front] == target]
        if len(members):
            return members[pbi[members].argmax()]


class MOEADD(GeneticOptimizer):
    """MOEA/DD with optional constraint violation tournaments."""

    def __init__(self, epoch, pop_size, *, delta=0.9, theta=5.0, n_neighbors=None, ref_dirs=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        if (
            not isinstance(n_neighbors, int)
            or not 2 <= n_neighbors <= pop_size
            or not 0 <= delta <= 1
            or not 0 <= theta < np.inf
        ):
            raise ValueError("Invalid neighborhood, mating probability or PBI penalty")
        self.n_neighbors, self.delta, self.theta, self.ref_dirs = n_neighbors, delta, theta, ref_dirs

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)
        self.directions = unit(self.weights)
        self.neighbors = cdist(self.weights, self.weights).argsort(axis=1, kind="stable")[
            :, : self.n_neighbors
        ]
        self.ideal = self.pop.get_costs().min(axis=0)
        self.region = np.dot(unit(self.pop.get_costs()), self.directions.T).argmax(axis=1)

    def parents(self, i):
        pool = np.flatnonzero(np.isin(self.region, self.neighbors[i]))
        if len(pool) < 2 or self.generator.random() >= self.delta:
            pool = np.arange(self.pop_size)
        pairs = self.generator.choice(pool, (2, 2))
        return [min((self.pop.agents[j] for j in pair), key=lambda a: a.cv) for pair in pairs]

    def insert(self, child):
        pool = self.pop.agents + [child]
        values = np.array([a.costs for a in pool])
        cv = np.array([a.cv for a in pool])
        self.ideal = np.minimum(self.ideal, child.costs)
        labels = np.append(self.region, (self.directions @ unit(child.costs)).argmax())
        scores = aggregate(values, self.weights[labels], self.ideal, "pbi", self.theta)
        victim = deletion(values, labels, cv, scores)
        pool.pop(victim)
        self.region = np.delete(labels, victim)
        self.pop = Population(pool)

    def evolve(self, epoch):
        for i in range(self.pop_size):
            self.insert(self.offspring(self.parents(i)))
