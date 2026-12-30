"""Preference regions for weight-vector evolution (Zhang et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead_stm import stable_assignment
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Agent, Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


class WVMOEAP(GeneticOptimizer):
    """Local DE and stable matching around one or more user preferences."""

    def __init__(self, epoch, pop_size, *, points=None, width=0.05, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.points = None if points is None else np.atleast_2d(np.asarray(points, float))
        self.width = width
        if not width > 0 or (
            self.points is not None
            and (
                not self.points.size
                or self.points.ndim != 2
                or len(self.points) * 2 > pop_size
                or not np.isfinite(self.points).all()
                or np.any(self.points < 0)
            )
        ):
            raise ValueError("Use positive width, nonnegative preferences and at least two members per group")

    def post_initialization_hook(self):
        self.ideal = self.pop.get_costs().min(0)
        targets = np.ones((1, len(self.ideal))) if self.points is None else self.points
        if targets.shape[1] != len(self.ideal):
            raise ValueError("Expected one weight per objective")
        self.groups = np.array_split(np.arange(self.pop_size), len(targets))
        self.weights = np.empty((self.pop_size, len(self.ideal)))
        self.neighbors = []
        for group, target in zip(self.groups, targets):
            w = simplex_design(len(self.ideal), len(group))
            self.weights[group] = target + self.width * (1 + 2 * w)
            self.neighbors.append(cdist(w, w).argsort(axis=1)[:, : max(2, (self.pop_size + 9) // 10)])

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        updated = list(self.pop.agents)
        for ids, neighborhood in zip(self.groups, self.neighbors):
            trials = []
            for i, local in zip(ids, neighborhood):
                a, b = self.generator.choice(
                    ids[local] if self.generator.random() < 0.9 else ids, 2, replace=False
                )
                trials.append(self.mutator.do(Agent(x[i] + 0.5 * (x[a] - x[b]))).solution)
            pool = [self.pop.agents[i] for i in ids] + self.make_agents(trials)
            costs = Population(pool).get_costs()
            self.ideal = np.minimum(self.ideal, costs.min(0))
            delta = costs - self.ideal
            w = self.weights[ids]
            scores = (delta[None, :, :] / w[:, None, :]).max(2)
            distance = (delta**2).sum(1, keepdims=True) - np.dot(delta, unit(w).T) ** 2
            for i, j in zip(ids, stable_assignment(scores, distance)):
                updated[i] = pool[j]
        self.pop = Population(updated)
