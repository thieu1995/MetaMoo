"""Regularity model-based estimation of distribution (Zhang et al.)."""

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import rank_agents


def local_models(x, m, k, rng):
    dim = min(m - 1, x.shape[1])
    centers = x[:k].copy()
    bases = [np.empty((0, x.shape[1])) for _ in centers]
    for _ in range(50):
        loss = []
        for c, b in zip(centers, bases):
            residual = x - c - np.dot(np.dot(x - c, b.T), b)
            loss.append((residual**2).sum(1))
        labels = np.argmin(loss, axis=0)
        previous = centers.copy()
        models = []
        for j in range(k):
            points = x[labels == j]
            if len(points) < 2:
                centers[j] = points[0] if len(points) else x[rng.integers(len(x))]
                bases[j] = np.empty((0, x.shape[1]))
                models.append((centers[j], bases[j], np.zeros(0), np.zeros(0), 1.0))
                continue
            centers[j] = points.mean(0)
            z = points - centers[j]
            _, s, v = np.linalg.svd(z, full_matrices=False)
            bases[j] = v[:dim]
            projection = np.dot(z, bases[j].T)
            noise = np.linalg.norm(s[dim:]) / np.sqrt(max(1, x.shape[1] - dim) * (len(z) - 1))
            models.append((centers[j], bases[j], projection.min(0), projection.max(0), noise))
        if np.linalg.norm(centers - previous, axis=1).max() <= 1e-5:
            break
    volumes = np.array([np.prod(b - a) if len(a) == dim else 0.0 for _, _, a, b, _ in models])
    return models, volumes / volumes.sum() if volumes.sum() > 0 else np.full(k, 1 / k)


class RMMEDA(Optimizer):
    """Learn and sample a mixture of local PCA models in decision space."""

    def __init__(self, epoch, pop_size, *, clusters=5, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(clusters, int) or clusters < 1:
            raise ValueError("clusters must be positive")
        self.epoch, self.pop_size, self.clusters = epoch, pop_size, clusters

    def evolve(self, epoch):
        n, rng = self.pop_size, self.generator
        models, p = local_models(self.pop.get_solutions(), self.problem.n_objs, min(self.clusters, n), rng)
        trials = []
        for i in rng.choice(len(models), size=n, p=p):
            center, basis, a, b, sigma = models[i]
            z = a + rng.uniform(-0.25, 1.25, len(a)) * (b - a)
            trials.append(center + np.dot(z, basis) + rng.normal(0, sigma, len(center)))
        pool = self.pop.agents + self.make_agents(trials)
        fronts = rank_agents(pool, n)
        last = list(fronts[-1])
        slots = n - sum(map(len, fronts[:-1]))
        while len(last) > slots:
            crowd = calculate_crowding_distance(np.array([pool[i].costs for i in last]))
            last.pop(np.argmin(crowd))
        self.pop = Population([pool[i] for row in [*fronts[:-1], last] for i in row])
