"""Heterogeneous ensemble infill (Guo et al.)."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.cpsmoea import ordered
from metamoo.core.prototype import Agent, Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.rbf import RBF


def dependence(x):
    d = cdist(x, x)
    d = d - d.mean(0) - d.mean(1)[:, None] + d.mean()
    return d / max(np.linalg.norm(d), 1e-12)


def swarm_features(x, y, rng):
    target = dependence(y[:, :1])
    pos = rng.random((12, x.shape[1]))
    velocity = np.zeros_like(pos)
    scores = np.full(len(pos), -np.inf)
    best = pos.copy()
    for _ in range(12):
        for i, row in enumerate(pos):
            mask = row > 0.5
            mask[row.argmax()] = True
            score = np.sum(dependence(x[:, mask]) * target) - 0.01 * mask.mean()
            if score > scores[i]:
                best[i], scores[i] = row, score
        velocity = (
            0.6 * velocity
            + 1.6 * rng.random(pos.shape) * (best - pos)
            + 1.6 * rng.random(pos.shape) * (best[scores.argmax()] - pos)
        )
        pos = np.clip(pos + velocity, 0, 1)
    winner = best[scores.argmax()]
    mask = winner > 0.5
    mask[winner.argmax()] = True
    return mask


def regressors(x, y, rng):
    radial = RBF().fit(x, y)
    _, centers = kmeans(x, 3 + int(np.sqrt(x.shape[1] + y.shape[1])), rng)
    dist = cdist(centers, centers)
    np.fill_diagonal(dist, np.inf)
    scale = np.maximum(dist.min(1), 1e-8)

    def phi(z):
        return np.column_stack((np.ones(len(z)), np.exp(-((cdist(z, centers) / scale) ** 2))))

    weights = np.linalg.lstsq(phi(x), y, rcond=1e-9)[0]

    def kernel(z):
        return 1 + np.exp(-cdist(z, x, "sqeuclidean") / x.shape[1])

    gram = kernel(x)

    def loss(a):
        w = a.reshape(y.shape)
        p = gram @ w
        residual = p - y
        slack = np.sign(residual) * np.maximum(0, np.abs(residual) - 0.1)
        return 0.5 * np.sum(w * p) + np.sum(slack**2), (p + 2 * gram @ slack).ravel()

    coef = minimize(loss, np.zeros(y.size), jac=True, method="L-BFGS-B").x.reshape(y.shape)
    return lambda z: np.stack((radial.predict(z), phi(z) @ weights, kernel(z) @ coef))


class HeEMOEA(SurrogateOptimizer):
    def __init__(self, *args, batch=5, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be positive")
        self.batch = batch

    def post_initialization_hook(self):
        self.mask = swarm_features(self.pop.get_solutions(), self.pop.get_costs(), self.generator)

    def ensemble(self):
        limit = self.initial_size + 25
        train = ordered(self.evaluated)
        if len(train) > limit:
            ids = self.generator.choice(np.arange(limit // 2, len(train)), limit - limit // 2, replace=False)
            train = train[: limit // 2] + [train[i] for i in ids]
        x, f = Population(train).get_solutions(), Population(train).get_costs()
        center = x.mean(0)
        x = x - center
        mu = f.mean(0)
        scale = np.maximum(f.std(0), 1e-8)
        _, s, v = np.linalg.svd(x, full_matrices=False)
        k = 1 + np.searchsorted(np.cumsum(s * s), 0.95 * (s @ s))

        def views(z):
            return z, z[:, self.mask], np.dot(z, v[:k].T)

        models = [regressors(a, (f - mu) / scale, self.generator) for a in views(x)]

        def lcb(z):
            outputs = np.concatenate([model(a) for model, a in zip(models, views(z - center))])
            return mu + scale * (outputs.mean(0) - 2 * outputs.std(0, ddof=1))

        return lcb

    def evolve(self, epoch):
        score = self.ensemble()
        x = self.sample(self.pop_size)
        for _ in range(self.inner):
            z = np.vstack((x, self.vary(x, self.pop_size)))
            virtual = [Agent(a, b) for a, b in zip(z, score(z))]
            x = Population(ordered(virtual)[: self.pop_size]).get_solutions()
        _, centers = kmeans(x, self.batch, self.generator)
        ids = unseen(centers, Population(self.evaluated).get_solutions())
        self.evaluate_infill(centers[ids] if len(ids) else self.sample(1))
        self.pop = Population(ordered(self.evaluated)[: self.pop_size])
