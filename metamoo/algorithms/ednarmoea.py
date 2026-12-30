"""Dropout-assisted adaptive reference optimization (Guo et al.)."""

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.armoea import ARMOEA, spread
from metamoo.core.prototype import Agent, Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.network import DenseNetwork


class DropoutModel:
    """Stochastic input and hidden masks stay enabled during prediction."""

    def __init__(self, x, y, rng):
        self.rng = rng
        self.net = DenseNetwork([x.shape[1], 40, 40, y.shape[1]], rng, lr=0.003)

    def forward(self, x):
        a, b, c, d, e, f = self.net.params
        z = x * (self.rng.random(x.shape) < 0.8) / 0.8
        h = np.maximum(np.dot(z, a) + b, 0)
        mask = 2 * (self.rng.random(h.shape) < 0.5)
        h *= mask
        t = np.tanh(np.dot(h, c) + d)
        return z, h, mask, t, np.dot(t, e) + f

    def fit(self, x, y, steps):
        self.center = (x.max(axis=0) + x.min(axis=0)) / 2
        self.base = (y.max(axis=0) + y.min(axis=0)) / 2
        self.scale = np.where(np.ptp(x, axis=0) > 0, np.ptp(x, axis=0) / 2, 1)
        self.span = np.where(np.ptp(y, axis=0) > 0, np.ptp(y, axis=0) / 2, 1)
        x = (x - self.center) / self.scale
        y = (y - self.base) / self.span
        for _ in range(steps):
            rows = self.rng.integers(len(x), size=x.shape[1])
            z, h, mask, t, p = self.forward(x[rows])
            error = (p - y[rows]) / len(rows)
            gt = np.dot(error, self.net.params[4].T) * (1 - t * t)
            gh = np.dot(gt, self.net.params[2].T) * mask * (h > 0)
            self.net.update(
                [np.dot(z.T, gh), gh.sum(0), np.dot(h.T, gt), gt.sum(0), np.dot(t.T, error), error.sum(0)]
            )

    def predict(self, x, draws):
        scaled = (x - self.center) / self.scale
        estimates = np.array([self.forward(scaled)[-1] for _ in range(draws)])
        return estimates.mean(0) * self.span + self.base, estimates.std(0) * self.span


class EDNARMOEA(ARMOEA, SurrogateOptimizer):
    """Train a dropout network on real data, then run AR-MOEA on predictions."""

    def __init__(self, epoch, pop_size, *, steps=100, draws=100, batch=3, delta=0.05, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            not all(isinstance(i, int) and i > 0 for i in (steps, draws, batch))
            or draws < 2
            or batch > pop_size
            or not 0 <= delta <= 1
        ):
            raise ValueError("Use positive steps, 2 or more draws, batch in [1,pop_size] and delta in [0,1]")
        self.steps, self.draws, self.batch, self.delta = steps, draws, batch, delta

    @property
    def initial_size(self):
        return self.initial or 11 * self.problem.n_dims - 1

    def post_initialization_hook(self):
        self.model = DropoutModel(self.pop.get_solutions(), self.pop.get_costs(), self.generator)
        self.previous_coverage = None
        self.recent = self.initial_size

    def estimate(self, x):
        means, std = self.model.predict(x, self.draws)
        agents = [Agent(row, value) for row, value in zip(x, means)]
        for a, s in zip(agents, std):
            a.uncertainty = s.mean()
        return agents

    def evolve(self, epoch):
        data = Population(self.evaluated)
        x, f = data.get_solutions(), data.get_costs()
        recent = np.arange(len(x) - self.recent, len(x))
        train = spread(f - f.min(0), recent, self.initial_size)
        self.model.fit(x[train], f[train], self.steps * (10 if epoch == 1 else 1))
        self.pop = Population(self.estimate(self.sample(self.pop_size)))
        ARMOEA.post_initialization_hook(self)
        if self.previous_coverage is None:
            self.previous_coverage = self.coverage
        for _ in range(self.inner):
            i, j = self.mating()
            parents = self.pop.get_solutions()
            children = self.estimate(self.mutator.batch(self.crossover.batch(parents[i], parents[j])))
            self.adapt(Population(children))
            self.select(self.pop.agents + children)
        means = self.pop.get_costs()
        score = np.linalg.norm(means, axis=1)
        if self.previous_coverage - self.coverage >= self.delta:
            score = -np.array([a.uncertainty for a in self.pop.agents])
        self.previous_coverage = self.coverage
        trials = self.pop.get_solutions()
        active = unseen(trials, x)
        if len(active):
            labels, centers = kmeans(means[active], self.batch, self.generator)
            groups = [active[labels == j] for j in range(len(centers))]
            points = trials[[g[score[g].argmin()] for g in groups]]
        else:
            points = self.sample(1)
        self.recent = len(self.evaluate_infill(points))
        self.pop = Population(list(self.evaluated))
