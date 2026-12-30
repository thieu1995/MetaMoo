"""Reference vector guided evolutionary algorithm (Cheng et al., 2016)."""

import math

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.vectors import adapt_vectors, vector_scores


def apd_survivors(values, vectors, penalty, cv=None):
    labels, scores = vector_scores(values, vectors, penalty)
    if cv is None:
        cv = np.zeros(len(values))
    keep = []
    for region in np.unique(labels):
        group = np.flatnonzero(labels == region)
        feasible = group[cv[group] <= 0]
        if len(feasible):
            keep.append(feasible[scores[feasible].argmin()])
        else:
            keep.append(group[cv[group].argmin()])
    return np.asarray(keep)


class RVEA(GeneticOptimizer):
    """Decompose by angular association and penalize large angular deviations."""

    def __init__(self, epoch, pop_size, *, alpha=2.0, fr=0.1, ref_dirs=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < alpha < np.inf or not 0 < fr <= 1:
            raise ValueError("Expected alpha > 0 and fr in (0,1]")
        self.alpha, self.fr, self.ref_dirs = alpha, fr, ref_dirs

    def post_initialization_hook(self):
        self.original = simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)
        self.vectors = self.original.copy()

    def adapt(self):
        self.vectors = adapt_vectors(self.original, self.pop.get_costs())

    def select(self, pool, epoch):
        penalty = self.problem.n_objs * (epoch / self.epoch) ** self.alpha
        keep = apd_survivors(pool.get_costs(), self.vectors, penalty, pool.get_cv())
        return Population([pool.agents[j] for j in keep])

    def evolve(self, epoch):
        pairs = self.generator.integers(len(self.pop.agents), size=(2, self.pop_size))
        pool = Population(self.pop.agents + self.children(*pairs))
        self.pop = self.select(pool, epoch)
        if epoch % math.ceil(self.fr * self.epoch) == 0:
            self.adapt()
