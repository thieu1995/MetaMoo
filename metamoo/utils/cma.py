"""Rank-one and rank-mu updates for independently sampled CMA-ES subspaces."""

import numpy as np


class GaussianStrategy:
    """Maintain two evolution paths and a symmetric principal-axis transform."""

    def __init__(self, mean, size, sigma=0.5):
        self.mean = np.array(mean, float)
        self.size, self.sigma = size, sigma
        d = len(mean)
        self.cov = np.eye(d)
        self.pc, self.ps = np.zeros((2, d))
        self.age = 0
        mu = size // 2
        w = np.log((size + 1) / 2) - np.log(np.arange(1, mu + 1))
        self.weights = w / w.sum()
        eff = self.effective = 1 / (self.weights @ self.weights)
        self.cs = (eff + 2) / (d + eff + 5)
        self.cc = (4 + eff / d) / (d + 4 + 2 * eff / d)
        self.c1 = 2 / ((d + 1.3) ** 2 + eff)
        self.cmu = min(1 - self.c1, 2 * (eff - 2 + 1 / eff) / ((d + 2) ** 2 + eff))
        self.damping = 1 + self.cs + 2 * max(0, np.sqrt((eff - 1) / (d + 1)) - 1)
        self.expected = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))

    def sample(self, rng):
        values, self.axes = np.linalg.eigh(self.cov)
        self.radii = np.sqrt(np.maximum(values, 1e-30))
        z = rng.normal(size=(self.size, len(self.mean)))
        return self.mean + self.sigma * np.dot(z * self.radii, self.axes.T)

    def update(self, ranked):
        """Recombine ordered samples and return whether a restart is needed."""
        self.age += 1
        d = len(self.mean)
        w = self.weights
        steps = (ranked[: len(w)] - self.mean) / self.sigma
        step = w @ steps
        self.mean = self.mean + self.sigma * step
        white = self.axes @ ((step @ self.axes) / self.radii)
        cs, cc = self.cs, self.cc
        self.ps = (1 - cs) * self.ps + np.sqrt(cs * (2 - cs) * self.effective) * white
        magnitude = np.linalg.norm(self.ps) / self.expected
        active = magnitude / np.sqrt(1 - (1 - cs) ** (2 * self.age)) < 1.4 + 2 / (d + 1)
        self.pc = (1 - cc) * self.pc + active * np.sqrt(cc * (2 - cc) * self.effective) * step
        self.sigma *= np.exp(np.clip(cs / self.damping * (magnitude - 1), -20, 20))
        retain = 1 - self.c1 - self.cmu + self.c1 * (not active) * cc * (2 - cc)
        self.cov = (
            retain * self.cov + self.c1 * np.outer(self.pc, self.pc) + np.dot(self.cmu * (steps.T * w), steps)
        )
        self.cov = 0.5 * (self.cov + self.cov.T)
        span = self.sigma * np.sqrt(np.maximum(0, self.cov.diagonal()))
        j = self.age % d
        axis = self.sigma * self.radii[j] * self.axes[:, j]
        return (
            self.radii.max() > 1e7 * self.radii.min()
            or np.any(self.mean == self.mean + 0.2 * span)
            or np.all(self.mean == self.mean + 0.1 * axis)
            or np.any(span > 1e4)
        )
