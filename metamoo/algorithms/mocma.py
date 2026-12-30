"""Multiobjective covariance matrix adaptation (Igel, Hansen and Roth)."""

import numpy as np

from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import constrained_fronts


def adapt_path(path, cov, steps, success):
    d = path.shape[1]
    cc, rate = 2 / (d + 2), 2 / (d * d + 6)
    skip = success >= 0.44
    path = (1 - cc) * path + np.sqrt(cc * (2 - cc)) * steps * (~skip[:, None])
    weight = 1 - rate + rate * cc * (2 - cc) * skip
    return path, weight[:, None, None] * cov + rate * path[:, :, None] * path[:, None, :]


class MOCMA(Optimizer):
    """Elitist multiobjective CMA with one adaptive strategy per individual."""

    target = 1 / 5.5

    def __init__(self, epoch, pop_size, *, sigma=0.5, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        self.epoch, self.pop_size, self.initial_sigma = epoch, pop_size, sigma

    def post_initialization_hook(self):
        self.means = self.pop.get_solutions()
        n, d = self.means.shape
        self.covariance = np.tile(np.eye(d), (n, 1, 1))
        self.path = np.zeros_like(self.means)
        self.sigma = np.full(n, self.initial_sigma, float)
        self.success = np.full(n, self.target)

    def evolve(self, epoch):
        n, d = self.means.shape
        z = self.generator.normal(size=(n, d))
        steps = np.einsum("nij,nj->ni", np.linalg.cholesky(self.covariance), z)
        x = self.means + self.sigma[:, None] * steps
        pool = Population(self.pop.agents + self.make_agents(x))
        raw = np.vstack((self.means, x))
        f = pool.get_costs() + 1e-6 * ((raw - pool.get_solutions()) ** 2).sum(1, keepdims=True)
        ranks, crowd = scores_from_fronts(f, constrained_fronts(f, pool.get_cv()))
        order = np.lexsort((-crowd, ranks))
        position = order.argsort()
        cp = self.target / (2 + self.target)
        success = (1 - cp) * self.success + cp * (position[n:] < position[:n])
        scale = self.sigma * np.exp((success - self.target) / ((1 + d / 2) * (1 - self.target)))
        path, cov = adapt_path(self.path, self.covariance, steps, success)
        ids = order[:n]
        self.pop = Population([pool.agents[i] for i in ids])
        self.means = raw[ids]
        self.sigma, self.success = scale[ids % n], success[ids % n]
        self.path = np.vstack((self.path, path))[ids]
        self.covariance = np.concatenate((self.covariance, cov))[ids]
