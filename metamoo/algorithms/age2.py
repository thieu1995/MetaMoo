"""Adaptive geometry-based many-objective evolutionary algorithm II (Panichella, 2022)."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population


def curvature(point):
    """Solve log(sum(x**p))=0 with Newton's method on positive coordinates."""
    log_x = np.log(point[point > 0])
    if len(log_x) < 2 or log_x.max() >= 0:
        return 1.0
    p = 1.0
    for _ in range(25):
        weights = np.exp(p * log_x)
        total = weights.sum()
        if not total:
            return 1.0
        step = np.log(total) * total / (weights @ log_x)
        p -= step
        if p <= 0.1:
            return 1.0
        if p >= 20:
            return 20.0
        if abs(step) < 1e-8:
            break
    return p


def geodesics(values, p):
    """Project both endpoints and their chord midpoint to the fitted Lp surface."""

    def project(x):
        # Normalize before exponentiation so tiny points stay on the surface.
        scale = np.max(np.abs(x), axis=-1, keepdims=True)
        y = x / np.where(scale > 0, scale, 1)
        radii = np.linalg.norm(y, ord=p, axis=-1, keepdims=True)
        return y / np.where(radii > 0, radii, 1)

    projected = project(values)
    i, j = np.triu_indices(len(values), 1)
    middle = project((projected[i] + projected[j]) / 2)
    lengths = np.linalg.norm(projected[i] - middle, axis=1) + np.linalg.norm(projected[j] - middle, axis=1)
    d = np.zeros((len(values), len(values)))
    d[i, j] = d[j, i] = lengths
    return d


def geometry(values, estimate=None):
    """Normalize using first-front axis extremes and estimate its curvature."""
    ideal = values.min(axis=0)
    shifted = values - ideal
    n, m = shifted.shape
    # Squared perpendicular distance to each positive coordinate axis.
    residual = np.sum(shifted**2, axis=1, keepdims=True) - shifted**2
    extremes = []
    for column in residual.T[: min(m, n)]:
        i = int(column.argmin())
        extremes.append(i)
        residual[i, :] = np.inf
    scale = shifted.max(axis=0)
    if len(extremes) == m:
        try:
            inverse = np.linalg.solve(shifted[extremes], np.ones(m))
            # A nearly singular hyperplane can put an intercept hundreds
            # of orders of magnitude below the observed range (e.g. DTLZ4).
            if np.all(inverse >= np.finfo(float).tiny) and np.isfinite(inverse).all():
                intercepts = 1 / inverse
                if np.all(intercepts >= scale * 1e-12):
                    scale = intercepts
        except np.linalg.LinAlgError:
            pass
    scale = np.where(scale > 0, scale, 1)
    normalized = shifted / scale
    if estimate is None:
        norms = np.linalg.norm(normalized, axis=1)
        norms[extremes] = np.inf
        p = curvature(normalized[norms.argmin()]) if n > m else 1.0
    else:
        p = estimate(normalized, extremes)
    return ideal, scale, extremes, p


class GeometryOptimizer(GeneticOptimizer):
    """Select by non-domination rank, then geometry-based survival score."""

    estimate = None
    distances = staticmethod(geodesics)

    def select(self, pool):
        fronts, _ = self.non_dominated_sorting(pool)
        values = Population(pool).get_costs()
        ideal, scale, extremes, p = geometry(values[fronts[0]], self.estimate)
        # A flat first front may leave a dominated row far outside its scale.
        span = np.ptp(values, axis=0)
        scale = np.where(scale < span * 1e-12, span, scale)
        ranks = []
        selected = []
        for rank, front in enumerate(fronts):
            x = (values[front] - ideal) / scale
            radius = np.maximum(np.linalg.norm(x, ord=p, axis=1), 1.0e-12)
            if rank:
                score = 1 / radius
            else:
                d = self.distances(x, p)
                score = np.zeros(len(front))
                chosen = np.zeros(len(front), dtype=bool)
                chosen[extremes] = True
                score[chosen] = np.inf
                # Maintain the two shortest distances to the growing selected set.
                nearest = np.sort(d[:, extremes], axis=1)[:, :2]
                while not chosen.all():
                    priority = nearest.sum(axis=1) / radius
                    priority[chosen] = -np.inf
                    i = priority.argmax()
                    chosen[i] = True
                    score[i] = priority[i]
                    nearest = np.sort(np.column_stack((nearest, d[:, i])), axis=1)[:, :2]
            for i in np.argsort(-score, kind="stable")[: self.pop_size - len(selected)]:
                selected.append(pool[front[i]])
                ranks.append((rank, -score[i]))
            if len(selected) == self.pop_size:
                break
        self.pop = Population(selected)
        self.ranks = ranks

    def post_initialization_hook(self):
        self.select(self.pop.agents)

    def tournament(self):
        candidates = self.generator.choice(self.pop_size, 2, replace=False)
        return self.pop.agents[min(candidates, key=self.ranks.__getitem__)]

    def evolve(self, epoch):
        a, b = self.pairs(2 * self.pop_size)
        winners = np.array([i if self.ranks[i] <= self.ranks[j] else j for i, j in zip(a, b)])
        children = self.children(*winners.reshape(2, self.pop_size))
        self.select(self.pop.agents + children)


class AGEMOEA2(GeometryOptimizer):
    """Newton curvature estimate and distances along the projected surface."""
