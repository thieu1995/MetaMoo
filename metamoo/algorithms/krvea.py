"""Kriging-assisted reference vector search."""

import math

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer, unseen
from metamoo.algorithms.rvea import apd_survivors
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.kriging import Kriging
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.vectors import adapt_vectors, vector_scores


def occupied(values, vectors):
    return np.unique(vector_scores(values, vectors, 0.0)[0])


def cluster_samples(values, n, rng):
    if len(values) <= n:
        return np.arange(len(values))
    labels, _ = kmeans(values, n, rng)
    selected = [rng.choice(np.flatnonzero(labels == i)) for i in np.unique(labels)]
    if len(selected) < n:
        remaining = np.setdiff1d(np.arange(len(values)), selected)
        selected.extend(rng.choice(remaining, n - len(selected), replace=False))
    return np.asarray(selected)


class KRVEA(SurrogateOptimizer):
    """Alternate surrogate RVEA with clustered active-vector infill."""

    def __init__(self, epoch, pop_size, *, mu=5, alpha=2.0, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(mu, int) or mu < 1 or not 0 < alpha < np.inf:
            raise ValueError("Expected positive mu and alpha")
        self.mu, self.alpha = mu, alpha

    @property
    def initial_size(self):
        return self.initial or 11 * len(self.problem.lb) - 1

    def post_initialization_hook(self):
        self.base = simplex_design(self.problem.n_objs, self.pop_size)
        self.vectors = self.base.copy()

    def surrogate_search(self, model):
        x = self.pop.get_solutions()
        for t in range(1, self.inner + 1):
            x = np.vstack((x, self.vary(x, len(x))))
            f = model.predict(x)
            ids = apd_survivors(f, self.vectors, f.shape[1] * (t / self.inner) ** self.alpha)
            x, f = x[ids], f[ids]
            if t % math.ceil(self.inner / 10) == 0:
                self.vectors = adapt_vectors(self.base, f)
        fresh = unseen(x, np.array([a.solution for a in self.evaluated]))
        if not len(fresh):
            return self.sample(1)
        return x[fresh]

    def infill(self, x, values, std):
        before = len(occupied(self.pop.get_costs(), self.base))
        now = len(occupied(values, self.base))
        active = self.vectors[occupied(values, self.vectors)]
        labels, _ = kmeans(active, min(len(active), self.mu), self.generator)
        groups, apd = vector_scores(values, active, values.shape[1])
        clusters = labels[groups]
        score = -std.mean(axis=1) if before - now > 0.05 * self.pop_size else apd
        keep = []
        for k in np.unique(clusters):
            members = np.flatnonzero(clusters == k)
            keep.append(members[score[members].argmin()])
        return x[keep]

    def maintain(self, new):
        n = self.initial_size - len(new)
        if n <= 0:
            self.pop = Population(new[-self.initial_size :])
            return
        old = self.pop.get_costs()
        active = occupied(np.array([a.costs for a in new]), self.vectors)
        unused = np.delete(self.vectors, active, axis=0)
        if len(unused):
            groups = vector_scores(old, unused, 0.0)[0]
        if len(unused) and len(np.unique(groups)) > n:
            unique = np.unique(groups)
            reps = unique[cluster_samples(unused[unique], n, self.generator)]
            keep = [self.generator.choice(np.flatnonzero(groups == j)) for j in reps]
        else:
            keep = cluster_samples(old, n, self.generator)
        self.pop = Population([self.pop.agents[i] for i in keep] + new)

    def fit(self):
        return Kriging(linear=True).fit(self.pop.get_solutions(), self.pop.get_costs())

    def evolve(self, epoch):
        model = self.fit()
        x = self.surrogate_search(model)
        f, std = model.predict(x, return_std=True)
        new = self.evaluate_infill(self.infill(x, f, std))
        self.maintain(new)
        self.vectors = adapt_vectors(self.base, self.pop.get_costs())
