"""Pareto adaptive scalarization in decomposition-based search."""

import numpy as np

from metamoo.algorithms.moead_de import MOEADDE
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import unit


def weighted_lp(values, weights, p):
    """Broadcast Lp scores including the infinity norm without large raw powers."""
    residual = np.abs(values) / np.maximum(weights, 1e-6)
    peak = residual.max(axis=-1)
    ratios = residual / np.where(peak > 0, peak, 1)[..., None]
    exponent = np.where(np.isinf(p), 1, p)
    norm = np.sum(ratios ** exponent[..., None], axis=-1) ** (1 / exponent)
    return peak * np.where(np.isinf(p), 1, norm)


class MOEADPaS(MOEADDE):
    """Adapt p to the proximity of selected solutions to each weight ray."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        powers=(*range(1, 11), np.inf),
        n_neighbors=None,
        max_replacements=None,
        **kwargs,
    ):
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        if max_replacements is None:
            max_replacements = (n_neighbors + 9) // 10
        super().__init__(
            epoch, pop_size, n_neighbors=n_neighbors, max_replacements=max_replacements, **kwargs
        )
        self.powers = np.asarray(powers, float)
        if self.powers.ndim != 1 or not len(self.powers) or not (self.powers >= 1).all():
            raise ValueError("powers must be a nonempty vector of exponents >= 1")

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.p = np.ones(self.pop_size)
        self.update_nadir()

    def update_nadir(self):
        first = front_indices(self.costs, 1)[0]
        self.nadir = self.costs[first].max(axis=0)

    def normalize(self, values):
        span = self.nadir - self.ideal
        return (values - self.ideal) / np.where(span > 0, span, 1)

    def scalarize(self, values, indices):
        return weighted_lp(self.normalize(values), self.weights[indices], self.p[indices])

    def replacements(self, child, indices):
        improve = self.scalarize(child.costs, indices) < self.scalarize(self.costs[indices], indices)
        return indices[improve][: self.max_replacements]

    def choose_power(self, values, w):
        scores = weighted_lp(values[:, None, :], w, self.powers)
        best = values[scores.argmin(axis=0)]
        ray = unit(w)
        distance = np.linalg.norm(best - (best @ ray)[:, None] * ray, axis=1)
        return self.powers[distance.argmin()]

    def evolve(self, epoch):
        super().evolve(epoch)
        self.update_nadir()
        scaled = self.normalize(self.costs)
        for i in np.flatnonzero(self.generator.random(self.pop_size) >= epoch / self.epoch):
            self.p[i] = self.choose_power(scaled, self.weights[i])
