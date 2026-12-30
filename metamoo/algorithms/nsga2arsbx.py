"""Adaptive simulated binary crossover for rotated problems."""

import numpy as np
from scipy.special import expit

from metamoo.algorithms._ranked import RankedGA, scores_from_fronts
from metamoo.core.mutator import PolynomialMutator
from metamoo.utils.pareto import front_indices


class NSGA2ARSBX(RankedGA):
    def __init__(self, epoch, pop_size, *, seed=None, repairer=None, verbose=False, save_history=False):
        super().__init__(
            epoch, pop_size, seed=seed, repairer=repairer, verbose=verbose, save_history=save_history
        )

    def ranking(self, f, epoch):
        return scores_from_fronts(f, front_indices(f))

    def post_initialization_hook(self):
        self.basis = np.eye(self.problem.n_dims)
        self.center = (self.problem.lb + self.problem.ub) / 2
        self.probability = 0.5
        self.labels = {}
        self.mutator = PolynomialMutator(self.problem.lb, self.problem.ub)
        self.mutator.generator = self.generator
        super().post_initialization_hook()

    def cross(self, a, b, rotated):
        # The translation cancels in differences and the midpoint is invariant.
        diff = (a - b) * 0.5
        diff[rotated] = np.dot(diff[rotated], self.basis)
        u = self.generator.random(diff.shape)
        beta = np.where(u < 0.5, 2 * u, 1 / (2 * (1 - u))) ** (1 / 3)
        beta *= self.generator.choice([-1.0, 1.0], size=diff.shape)
        diff *= np.where(self.generator.random(diff.shape) < 0.5, 1.0, beta)
        diff[rotated] = np.dot(diff[rotated], self.basis.T)
        center = (a + b) * 0.5
        return np.stack((center + diff, center - diff), axis=1).reshape(-1, a.shape[1])

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        k = (len(x) + 1) // 2
        a, b = self.mating()[:, :k]
        rotated = np.arange(k) >= int(np.floor(self.probability * k + 0.5))
        y = self.cross(x[a], x[b], rotated)[: len(x)]
        children = self.make_agents(self.mutator.batch(y))
        self.labels.update(zip(children, np.repeat(rotated, 2)))
        self.select(self.pop.agents + children, epoch)
        self.labels = {a: self.labels[a] for a in self.pop.agents if a in self.labels}
        rate = (1 + len(self.labels) - sum(self.labels.values())) / (len(self.labels) + 2)
        scale = self.problem.n_objs * np.sqrt(x.shape[1]) * (epoch + 1) / (self.epoch + 1)
        self.probability = expit(scale * (rate - 0.5))
        survivors = self.pop.get_solutions()
        self.center = survivors.mean(axis=0)
        z = survivors - self.center
        self.basis = np.linalg.eigh(np.dot(z.T, z))[1][:, ::-1]
