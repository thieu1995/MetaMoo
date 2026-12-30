"""Entropy-search Bayesian coevolution (Bian et al.)."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import entr

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.cpsmoea import ordered
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.kriging import Kriging
from metamoo.utils.pareto import front_indices
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize, region_rounds
from metamoo.utils.vectors import adapt_vectors, vector_scores


def entropy(x, f):
    near = cdist(f, f).argsort(axis=1)[:, :10]
    mass = normalize(x)[near]
    total = mass.sum(axis=1, keepdims=True)
    prob = np.where(total > 0, mass / np.maximum(total, 1e-12), 1 / near.shape[1])
    return entr(prob).sum((1, 2)) / np.log(2)


def local_models(x, f, limit, rng):
    _, centers = kmeans(x, 1 + int(np.ceil(max(0, len(x) - limit) / 20)), rng)
    for _ in range(20):
        weights = 1 / np.maximum(cdist(x, centers, "sqeuclidean"), 1e-12)
        coeff = (weights / weights.sum(1, keepdims=True)) ** 2
        centers = np.dot(coeff.T, x) / coeff.sum(0)[:, None]
    models = [Kriging().fit(x[ids], f[ids]) for ids in cdist(centers, x).argsort(1)[:, :limit]]

    def predict(z):
        groups = cdist(z, centers).argmin(1)
        result = np.empty((len(z), f.shape[1]))
        for i in np.unique(groups):
            result[groups == i] = models[i].predict(z[groups == i])
        return result

    return predict


def distance(f):
    return (normalize(f) ** (1 / f.shape[1])).mean(1) ** f.shape[1]


class ESBCEO(SurrogateOptimizer):
    def __init__(self, *args, batch=5, local=80, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isinstance(i, int) for i in (batch, local)) or local < 2 or batch < 1:
            raise ValueError("local >= 2 and batch >= 1 required")
        self.local, self.batch = local, batch

    def evolve(self, epoch):
        n, m = self.pop_size, self.problem.n_objs
        rng = self.generator
        db = Population(self.evaluated)
        known, f = db.get_solutions(), db.get_costs()
        predict = local_models(known, f, self.local, rng)
        weights = simplex_design(m, n)
        neighbors = cdist(weights, weights).argsort(1)[:, : max(2, n // 10)]
        ids = rng.choice(len(f), n)
        x, g = known[ids], f[ids]
        y, h = x.copy(), g.copy()
        ideal = f.min(0)
        for t in range(self.inner):
            pairs = [
                rng.choice(row if rng.random() < 0.9 else np.arange(n), 2, replace=False) for row in neighbors
            ]
            a, b = np.array(pairs).T
            trials = self.mutator.batch(np.clip(x + 0.5 * (x[a] - x[b]), self.problem.lb, self.problem.ub))
            pred = predict(trials)
            ideal = np.minimum(ideal, pred.min(0))
            for i, row in enumerate(neighbors):
                old = ((g[row] - ideal) * weights[row]).max(1)
                new = ((pred[i] - ideal) * weights[row]).max(1)
                replace = row[old > new][:2]
                x[replace], g[replace] = trials[i], pred[i]
            children = self.vary(y, n)
            y = np.vstack((y, children))
            h = np.vstack((h, predict(children)))
            groups, apd = vector_scores(h, adapt_vectors(weights, h), m * (epoch / self.epoch) ** 2)
            take = region_rounds(groups, apd, n)
            y, h = y[take], h[take]
            if (t + 1) % 3 == 0:
                z, v = np.vstack((x, y)), np.vstack((g, h))
                fronts = front_indices(v, n)
                fixed = [i for group in fronts[:-1] for i in group]
                last = np.asarray(fronts[-1])
                merit = -entropy(z[last], v[last]) if fixed else distance(v[last])
                pick = fixed + last[merit.argsort()[: n - len(fixed)]].tolist()
                x, g = z[pick], v[pick]
                y, h = x.copy(), g.copy()
        candidates = np.vstack((x, y, trials, children))
        candidates = candidates[unseen(candidates, known)]
        if not len(candidates):
            candidates = self.sample(self.batch)
        costs = predict(candidates)
        groups, _ = kmeans(candidates, self.batch, rng)
        q = 0.5 - 0.5 * np.cos(np.pi * epoch / self.epoch)
        score = (1 - q) * distance(costs) - q * entropy(candidates, costs)
        pick = region_rounds(groups, score, len(np.unique(groups)))
        self.evaluate_infill(candidates[pick])
        self.pop = Population(ordered(self.evaluated)[:n])
