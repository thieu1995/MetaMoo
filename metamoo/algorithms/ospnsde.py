"""Objective space forecasting with nondominated DE."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsde import NSDE
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.volume import hypervolume, reference_margin


def forecast(history, horizon):
    current = history[-1]
    aligned = [
        f[f[:, 0].argsort()] if len(f) == len(current) else f[cdist(current, f).argmin(1)] for f in history
    ]
    data = np.array(aligned)
    x, y = data[:-1], data[1:]
    denom = (x * x).sum(0)
    coef = np.divide((x * y).sum(0), denom, out=np.ones_like(denom), where=denom > 1e-14)
    gain = data[0] - data[-1]
    improved = (gain > 0).all(1)
    if improved.any():
        best = np.where(improved, np.linalg.norm(gain, axis=1), -1).argmax()
        coef = coef[best]
    return data[-1] * np.clip(coef, -2.0, 2.0) ** min(horizon, 100)


def mixture(x, count, rng, span):
    labels, centers = kmeans(x, max(1, int(np.sqrt(len(x)))), rng)
    rows = []
    for label in rng.choice(labels, count):
        diff = x[labels == label] - centers[label]
        noise = rng.standard_normal(len(diff)) @ diff / np.sqrt(len(diff))
        rows.append(centers[label] + noise + 0.01 * span * rng.normal(size=len(span)))
    return rows


class OSPNSDE(NSDE):
    def __init__(self, *args, horizon=50, growth=0.2, steps=10, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isinstance(v, int) and v >= 1 for v in (horizon, steps)) or not 0 <= growth < np.inf:
            raise ValueError("Use positive horizon and steps and nonnegative growth")
        self.horizon, self.growth, self.steps = horizon, growth, steps

    def post_initialization_hook(self):
        self.window = []
        self.lookahead = self.horizon
        self.forecasts = 0

    def follow(self, agent, target):
        best = [agent]

        def loss(x):
            candidate = self.make_agent(x)
            value = np.linalg.norm(candidate.costs - target)
            if candidate.cv < best[0].cv or (
                candidate.cv == best[0].cv and value < np.linalg.norm(best[0].costs - target)
            ):
                best[0] = candidate
            return value

        minimize(
            loss,
            agent.solution,
            method="SLSQP",
            bounds=list(zip(self.problem.lb, self.problem.ub)),
            options={"maxiter": self.steps},
        )
        return best[0]

    def volume(self, f):
        if f.shape[1] <= 3:
            return hypervolume(f, self.ref)
        covered = np.zeros(len(self.sites), bool)
        for row in f:
            covered |= (row <= self.sites).all(1)
        return covered.mean()

    def evolve(self, epoch):
        front = sorted(self.find_extreme_points(self.pop.agents), key=lambda a: a.costs[0])
        f = Population(front).get_costs()
        if not self.window:
            self.ref = reference_margin(self.pop.get_costs())
            if f.shape[1] > 3:
                self.sites = self.generator.uniform(f.min(0), self.ref, size=(4096, f.shape[1]))
            self.baseline = self.volume(f)
        self.window.append(f)
        trigger = len(f) < 0.9 * self.pop_size and self.volume(f) >= (1 + self.growth) * self.baseline
        if len(self.window) < 4 or not (trigger or epoch == 10):
            super().evolve(epoch)
            return
        targets = forecast(self.window, self.lookahead)
        new = [self.follow(a, t) for a, t in zip(front, targets)]
        if len(new) < self.pop_size:
            extra = mixture(
                Population(new).get_solutions(),
                self.pop_size - len(new),
                self.generator,
                self.problem.ub - self.problem.lb,
            )
            new.extend(self.make_agents(extra))
        self.pop = Population(new)
        self.forecasts += 1
        self.lookahead = max(1, self.lookahead // 2)
        self.window = []
