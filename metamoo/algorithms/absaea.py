"""Adaptive Bayesian infill for reference-vector search."""

import numpy as np

from metamoo.algorithms.krvea import KRVEA
from metamoo.algorithms.rvea import apd_survivors
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import angles, normalize


def training_ids(data, maximum, rng):
    if len(data) <= maximum:
        return np.arange(len(data))
    order = np.concatenate(rank_agents(data))
    half = maximum // 2
    return np.r_[order[:half], rng.choice(order[half:], maximum - half, replace=False)]


class ABSAEA(KRVEA):
    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.batch_vectors = self.base.copy()

    def fit(self):
        ids = training_ids(self.evaluated, self.initial_size + 25, self.generator)
        self.pop = Population([self.evaluated[i] for i in ids])
        return Kriging().fit(self.pop.get_solutions(), self.pop.get_costs())

    def infill(self, x, values, std):
        t = min(1.0, self.nfe_counter / (self.initial_size + self.epoch * self.mu))
        self.variance_weight = 0.5 * (1 - np.cos(np.pi * t))
        fit = (1 - self.variance_weight) * normalize(values) + self.variance_weight * normalize(std**2)
        if t <= 0.5:
            phi = angles(fit - fit.min(axis=0), self.batch_vectors)
            labels = phi.argmin(axis=1)
            keep = []
            for label in np.unique(labels):
                ids = np.flatnonzero(labels == label)
                keep.append(ids[phi[ids, label].argmin()])
        else:
            keep = apd_survivors(fit, self.batch_vectors, fit.shape[1] * t**self.alpha)
        if len(keep) > self.mu:
            keep = self.generator.choice(keep, self.mu, replace=False)
        return x[keep]

    def maintain(self, new):
        self.pop = Population(list(self.evaluated))
        span = np.ptp(self.pop.get_costs(), axis=0)
        self.batch_vectors = self.base * np.where(span > 0, span, 1)
