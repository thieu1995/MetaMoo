"""Independent Gaussian process models with a shared input design."""

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist


def latin_design(n, lower, upper, rng):
    """Draw one jittered point per marginal stratum."""
    d = len(lower)
    ranks = np.column_stack([rng.permutation(n) for _ in range(d)])
    return lower + (upper - lower) * (ranks + rng.random((n, d))) / n


class Kriging:
    """Kriging with constant or linear trend and a Gaussian correlation kernel.

    Candidate inverse length scales are compared by concentrated likelihood.
    Each output selects its own scale. Coincident observations are averaged.
    """

    def __init__(self, linear=False, scales=(0.01, 0.05, 0.2, 1.0, 5.0), nugget=1e-8):
        self.linear = linear
        self.scales = scales
        self.nugget = nugget

    def design(self, x):
        ones = np.ones((len(x), 1))
        return np.hstack((ones, x)) if self.use_linear else ones

    def fit(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float).reshape(len(x), -1)
        unique, index, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        means = np.zeros((len(unique), y.shape[1]))
        np.add.at(means, index.ravel(), y)
        means /= counts[:, None]
        self.offset = unique.mean(axis=0)
        self.width = unique.std(axis=0)
        self.width[self.width == 0] = 1.0
        self.x = (unique - self.offset) / self.width
        self.use_linear = self.linear and len(unique) > unique.shape[1] + 1
        trend = self.design(self.x)
        distances = cdist(self.x, self.x, "sqeuclidean")
        scores = np.full(y.shape[1], np.inf)
        models = [None] * len(scores)
        for scale in self.scales:
            cov = np.exp(-scale * distances)
            cov.flat[:: len(cov) + 1] += self.nugget
            factor = cholesky(cov, lower=True)
            whitened = solve_triangular(factor, trend, lower=True)
            z = solve_triangular(factor, means, lower=True)
            beta = np.linalg.lstsq(whitened, z, rcond=None)[0]
            residual = z - np.dot(whitened, beta)
            var = np.mean(residual**2, axis=0)
            criterion = np.log(np.maximum(var, 1e-30)) + 2 * np.log(factor.diagonal()).mean()
            weights = cho_solve((factor, True), means - np.dot(trend, beta))
            precision = np.linalg.pinv(np.dot(whitened.T, whitened))
            for j in np.flatnonzero(criterion < scores):
                scores[j] = criterion[j]
                models[j] = (scale, factor, whitened, precision, beta[:, j], weights[:, j], var[j])
        self.models = models
        return self

    def predict(self, x, return_std=False):
        x = (np.atleast_2d(x) - self.offset) / self.width
        basis = self.design(x)
        distances = cdist(x, self.x, "sqeuclidean")
        means = []
        errors = []
        for scale, factor, trend, precision, beta, weights, var in self.models:
            k = np.exp(-scale * distances)
            means.append(np.dot(basis, beta) + np.dot(k, weights))
            if return_std:
                u = solve_triangular(factor, k.T, lower=True).T
                diff = basis - np.dot(u, trend)
                mse = 1 - (u * u).sum(axis=1) + (np.dot(diff, precision) * diff).sum(axis=1)
                errors.append(np.sqrt(var * np.maximum(0, mse)))
        result = np.column_stack(means)
        return (result, np.column_stack(errors)) if return_std else result


def expected_improvement(mean, std, best):
    """Analytic Gaussian expected improvement for minimization."""
    from scipy.special import ndtr

    gain = best - np.asarray(mean, float)
    std = np.asarray(std, float)
    z = gain / np.where(std > 0, std, 1.0)
    ei = gain * ndtr(z) + std * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return np.maximum(0, np.where(std > 0, ei, gain))
