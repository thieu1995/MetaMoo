"""Adaptive directional generation (He et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ibea import additive_epsilon, indicator_survivors, log_contributions
from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit
from metamoo.utils.vectors import vector_scores


def leaders(pool, w, penalty, eligible):
    labels, score = vector_scores(Population(pool).get_costs(), w, penalty)
    return [
        group[score[group].argmin()]
        for i in np.unique(labels[eligible])
        for group in [eligible[labels[eligible] == i]]
    ]


class DGEA(NSGA2):
    """Maintain separate search and reporting populations."""

    def __init__(self, epoch, pop_size, *, references=10, survival="rvea", **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            not isinstance(references, int)
            or references < 1
            or survival not in ("rvea", "nsga2", "ibea", "spea2")
        ):
            raise ValueError("Invalid references or survival")
        self.references, self.survival = references, survival

    @property
    def initial_size(self):
        return 2 * self.pop_size

    def post_initialization_hook(self):
        self.work = self.pop.agents
        self.pop = Population(self.work[: self.pop_size])
        self.w = simplex_design(self.problem.n_objs, self.pop_size)

    def sample_directions(self, penalty):
        n, rng = self.pop_size, self.generator
        fronts = rank_agents(self.work, n)
        if len(fronts[0]) < self.references:
            prefix = fronts[0]
            last = np.setdiff1d(np.arange(len(self.work)), prefix)
        else:
            prefix = [i for group in fronts[:-1] for i in group]
            last = np.asarray(fronts[-1])
        ids = prefix + leaders(self.work, self.w, penalty, last)
        self.work = [self.work[i] for i in ids]
        x = Population(self.work).get_solutions()
        good = np.flatnonzero(np.isin(ids, fronts[0]))
        bad = np.setdiff1d(np.arange(len(x)), good)
        origin = x[rng.choice(good)]
        endpoints = np.r_[rng.permutation(bad), rng.permutation(good)][: self.references]
        vectors = unit(x[endpoints] - origin)
        projection = np.dot(x[good] - origin, vectors.T)
        spread = projection.std(0, ddof=int(len(good) > 1)) * (1 + (len(bad) + 1) / len(x))
        draws = rng.normal(size=(max(n // self.references, 10), len(vectors))) * spread
        return origin + (draws[:, :, None] * vectors).reshape(-1, x.shape[1])

    def evolve(self, epoch):
        penalty = self.problem.n_objs * ((epoch + 1) / (self.epoch + 2)) ** 2
        x = np.clip(self.sample_directions(penalty), self.problem.lb, self.problem.ub)
        children = self.make_agents(self.mutator.batch(x))
        self.work = self.work + children
        pool = self.pop.agents + children
        n = self.pop_size
        if self.survival == "nsga2":
            self.pop = Population(self.survivors(pool, rank_agents(pool, n)))
        elif self.survival == "spea2":
            self.pop, _ = strength_selection(pool, n)
        else:
            if self.survival == "rvea":
                keep = leaders(pool, self.w, penalty, np.arange(len(pool)))
            else:
                loss = log_contributions(additive_epsilon(Population(pool).get_costs()), 0.05)
                keep = indicator_survivors(loss, n)
            self.pop = Population([pool[i] for i in keep])
