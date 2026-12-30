"""Surrogate-assisted MOEA/D with fuzzy local models and batched infill."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.kriging import Kriging, expected_improvement
from metamoo.utils.ref_point import simplex_design


def maximum_moments(mean, std):
    """Moment-match the maximum of independent normal coordinates in sequence."""
    mu = mean[..., 0]
    var = std[..., 0] ** 2
    for j in range(1, mean.shape[-1]):
        other = mean[..., j]
        v = std[..., j] ** 2
        tau = np.sqrt(var + v)
        z = (mu - other) / np.where(tau > 0, tau, 1.0)
        prob = ndtr(z)
        term = tau * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        second = (var + mu**2) * prob + (v + other**2) * (1 - prob) + (mu + other) * term
        mu = np.where(tau > 0, mu * prob + other * (1 - prob) + term, np.maximum(mu, other))
        var = np.where(tau > 0, np.maximum(0.0, second - mu**2), 0.0)
    return mu, np.sqrt(var)


def local_models(x, f, n, stride, rng):
    count = 1 + max(0, int(np.ceil((len(x) - n) / stride)))
    _, centers = kmeans(x, count, rng)
    for _ in range(50):
        inv = 1 / np.maximum(cdist(x, centers), 1e-12) ** 2
        membership = (inv / inv.sum(axis=1, keepdims=True)) ** 2
        updated = np.dot(membership.T, x) / membership.sum(axis=0)[:, None]
        if np.allclose(centers, updated, atol=1e-7):
            break
        centers = updated
    groups = cdist(centers, x).argsort(axis=1)[:, :n]
    return centers, [Kriging().fit(x[ids], f[ids]) for ids in groups]


class MOEADEGO(SurrogateOptimizer):
    def __init__(self, *args, batch=5, local=80, stride=20, delta=0.9, max_replacements=2, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            any(not isinstance(i, int) or i < 1 for i in (batch, local, stride, max_replacements))
            or local < 2
            or not 0 <= delta <= 1
        ):
            raise ValueError("Invalid cluster, batch or replacement settings")
        self.batch, self.local, self.stride = batch, local, stride
        self.delta, self.max_replacements = delta, max_replacements

    @property
    def initial_size(self):
        return self.initial or 11 * self.problem.n_dims - 1

    def post_initialization_hook(self):
        self.w = simplex_design(self.problem.n_objs, self.pop_size)
        self.near = cdist(self.w, self.w).argsort(axis=1)[:, : max(2, int(np.ceil(0.1 * self.pop_size)))]

    def acquisition(self, x):
        closest = cdist(x, self.centers).argmin(axis=1)
        scores = np.empty((len(x), self.pop_size))
        for i in np.unique(closest):
            rows = np.flatnonzero(closest == i)
            mean, std = self.models[i].predict(x[rows], True)
            mu, sigma = maximum_moments((mean - self.ideal)[:, None, :] * self.w, std[:, None, :] * self.w)
            scores[rows] = expected_improvement(mu, sigma, self.best)
        return scores

    def evolve(self, epoch):
        known, f = self.pop.get_solutions(), self.pop.get_costs()
        self.ideal = f.min(axis=0)
        self.best = np.array([((f - self.ideal) * w).max(axis=1).min() for w in self.w])
        self.centers, self.models = local_models(known, f, self.local, self.stride, self.generator)
        x = self.sample(self.pop_size)
        scores = np.diag(self.acquisition(x)).copy()
        for _ in range(self.inner):
            pools = [
                self.generator.permutation(group if self.generator.random() < self.delta else self.pop_size)
                for group in self.near
            ]
            a, b = np.array([p[:2] for p in pools]).T
            trial = self.mutator.batch(x + 0.5 * (x[a] - x[b]))
            gain = self.acquisition(trial)
            for i, p in enumerate(pools):
                idx = p[gain[i, p] > scores[p]][: self.max_replacements]
                x[idx], scores[idx] = trial[i], gain[i, idx]
        ids = unseen(x, known)
        if len(ids):
            labels, centers = kmeans(x[ids], self.batch, self.generator)
            keep = []
            for j in range(len(centers)):
                group = ids[labels == j]
                keep.append(group[scores[group].argmax()])
            points = x[keep]
        else:
            points = self.sample(1)
        self.evaluate_infill(points)
        self.pop = Population(list(self.evaluated))
