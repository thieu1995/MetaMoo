"""Online inter-task transfer in MO-MFEA-II (Bali et al.)."""

import numpy as np
from scipy.optimize import minimize_scalar

from metamoo.algorithms.momfea import MOMFEA


def estimate(a, b, k, rng):
    def model(x):
        data = np.vstack((x, rng.random((len(x) // 10, x.shape[1]))))
        mu, sigma = data.mean(0), np.maximum(data.std(0, ddof=1), 1e-8)
        return lambda z: (-np.log(sigma) - 0.5 * ((z - mu) / sigma) ** 2).sum(1)

    p, q = model(a), model(b)
    within = np.r_[p(a), q(b)]
    outside = np.r_[q(a), p(b)]

    def loss(r):
        weight = 0.5 * (k - 1) * r / k
        return -np.logaddexp(within + np.log1p(-weight), outside + np.log(weight)).sum()

    best = minimize_scalar(loss, bounds=(0, 1), method="bounded").x
    return np.clip(best + rng.normal(0, 0.01), 0, 1)


class MOMFEAII(MOMFEA):
    """Estimate cross-task mating probabilities before each mating round."""

    def probabilities(self):
        k = len(self.groups)
        matrix = np.eye(k)
        data = [np.array([a.genome for a in group]) for group in self.groups]
        for i in range(k):
            for j in range(i):
                d = min(self.problems[i].n_dims, self.problems[j].n_dims)
                matrix[i, j] = matrix[j, i] = estimate(data[i][:, :d], data[j][:, :d], k, self.generator)
        return matrix

    def fallback(self, parent, task):
        group = self.groups[task]
        return group[self.generator.integers(len(group))].genome
