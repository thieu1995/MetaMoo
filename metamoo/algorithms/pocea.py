"""Paired offspring generation for constrained large-scale problems."""

import math

import numpy as np

from metamoo.core.mutator import PolynomialMutator
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles
from metamoo.utils.vectors import adapt_vectors, vector_scores


def competition_step(x, v, loser, winner, rng):
    r1, r2 = rng.random((2, len(loser), 1))
    velocity = r1 * v[loser] + r2 * (x[winner] - x[loser])
    move = x[loser] + velocity + r1 * (velocity - v[loser])
    return np.vstack((move, x[winner])), np.vstack((velocity, v[winner]))


def relaxed_limit(cv, ratio):
    return (1 - ratio) * cv.min() + ratio * cv.mean()


class POCEA(Optimizer):
    """Pairwise competition under region-specific constraint thresholds."""

    def __init__(self, epoch, pop_size, *, k=5, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be positive")
        self.epoch, self.pop_size, self.k = epoch, pop_size, k

    def post_initialization_hook(self):
        m = self.problem.n_objs
        self.original = simplex_design(m, self.pop_size)
        self.small = simplex_design(m, max(1, self.pop_size // self.k))
        self.vectors, self.mating_vectors = self.original, self.small
        self.velocity = np.zeros_like(self.pop.get_solutions())
        self.mutator = PolynomialMutator(self.problem.lb, self.problem.ub, seed=self.generator)

    def pairs(self):
        costs = self.pop.get_costs()
        cv = self.pop.get_cv()
        shifted = costs - costs.min(axis=0)
        phi = angles(shifted, self.mating_vectors)
        closest = np.argsort(np.linalg.norm(shifted, axis=1))[: self.k]
        feasible = np.mean(cv < 1e-6)
        pairs = []
        for col in phi.T:
            group = np.argsort(col)[: self.k]
            if col[group].mean() >= np.pi / (2 * len(self.mating_vectors)):
                group = np.union1d(group, closest)
                limit = cv[group].max()
            else:
                limit = relaxed_limit(cv[group], feasible)
            a, b = self.generator.choice(group, 2, replace=len(group) == 1)
            scores = np.linalg.norm(costs[[a, b]], axis=1) if max(cv[a], cv[b]) <= limit else cv[[a, b]]
            pairs.append((b, a) if scores[0] < scores[1] else (a, b))
        return np.asarray(pairs).T

    def select(self, pool, progress):
        cv = pool.get_cv()
        labels, score = vector_scores(pool.get_costs(), self.vectors, progress**2)
        occupied = np.unique(labels)
        quota = math.ceil(self.pop_size / len(occupied))
        ratio = np.mean(cv < 1e-6)
        keep = []
        for i in occupied:
            group = np.flatnonzero(labels == i)
            eps = cv[group].max() if len(group) < quota else relaxed_limit(cv[group], ratio)
            valid = group[cv[group] <= eps]
            keep.append(valid[score[valid].argmin()] if len(valid) else group[cv[group].argmin()])
        return keep

    def evolve(self, epoch):
        loser, winner = self.pairs()
        x, v = competition_step(self.pop.get_solutions(), self.velocity, loser, winner, self.generator)
        children = self.make_agents(self.mutator.batch(x))
        pool = Population(self.pop.agents + children)
        keep = self.select(pool, epoch / self.epoch)
        self.pop = Population([pool.agents[j] for j in keep])
        self.velocity = np.vstack((self.velocity, v))[keep]
        if epoch % math.ceil(self.epoch / 10) == 0:
            self.vectors = adapt_vectors(self.original, self.pop.get_costs())
            self.mating_vectors = adapt_vectors(self.small, self.pop.get_costs())
