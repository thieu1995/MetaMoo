"""Front estimation for decomposition-based weight adaptation."""

import math

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.linalg import helmert
from scipy.spatial import Delaunay, QhullError

from metamoo.algorithms.moead_vov import MOEADVOV
from metamoo.utils.pareto import front_indices


def supported_rays(x, rays, alpha):
    m = x.shape[1]
    if m > 4 or np.isinf(alpha) or len(x) < m:
        return rays
    basis = helmert(m).T
    points = np.dot(x, basis)
    test = np.dot(rays, basis)
    if m == 2:
        ordered = np.sort(points[:, 0])
        clusters = np.split(ordered, 1 + np.flatnonzero(np.diff(ordered) > alpha))
        valid = np.zeros(len(test), bool)
        for part in clusters:
            if len(part) > 1:
                valid |= (test[:, 0] >= part[0]) & (test[:, 0] <= part[-1])
        return rays[valid]
    try:
        tri = Delaunay(points)
    except QhullError:
        return rays
    simplex = points[tri.simplices]
    edges = simplex[:, 1:] - simplex[:, 0:1]
    good = np.abs(np.linalg.det(edges)) > 1e-14
    radii = np.full(len(edges), np.inf)
    if good.any():
        rhs = 0.5 * np.sum(edges[good] ** 2, axis=2, keepdims=True)
        centers = np.linalg.solve(edges[good], rhs)
        radii[good] = np.linalg.norm(centers[:, :, 0], axis=1)
    if radii.min() > alpha:
        return rays
    index = tri.find_simplex(test)
    return rays[(index >= 0) & (radii[index] <= alpha)]


def nondominated_points(points):
    if not len(points):
        return points
    if points.shape[1] == 2 or len(points) <= 1000:
        return points[front_indices(points, limit=1)[0]]
    keep = np.ones(len(points), bool)
    for start in range(0, len(points), 128):
        part = points[start : start + 128]
        weak = np.ones((len(part), len(points)), bool)
        strict = np.zeros_like(weak)
        for j in range(points.shape[1]):
            weak &= part[:, j, None] >= points[:, j]
            strict |= part[:, j, None] > points[:, j]
        keep[start : start + len(part)] = ~(weak & strict).any(axis=1)
    return points[keep]


class MOEADPFE(MOEADVOV):
    """Estimate a radial response surface before redistributing weights."""

    def __init__(self, epoch, pop_size, *, frequency=0.1, alpha=0.1, **kwargs):
        if not 0 < frequency <= 1 or not alpha > 0:
            raise ValueError("Invalid frequency or alpha")
        period = math.ceil(epoch * frequency)
        super().__init__(epoch, pop_size, period=period, updates=max(1, (epoch - 1) // period), **kwargs)
        self.alpha = alpha

    def estimate(self, normalized):
        samples = np.unique(normalized, axis=0)
        samples = samples[samples.sum(axis=1) > 0]
        if len(samples) < 2:
            return samples
        radius = samples.sum(axis=1)
        x, idx = np.unique(samples / radius[:, None], axis=0, return_index=True)
        rays = supported_rays(x, self.grid, self.alpha)
        if not len(rays):
            return rays
        model = RBFInterpolator(
            x,
            radius[idx],
            kernel="gaussian",
            epsilon=np.sqrt(np.log(2)),
            degree=0,
            smoothing=1e-8,
            neighbors=128 if len(x) > 256 else None,
        )
        predictions = model(rays)
        valid = np.isfinite(predictions) & (predictions > 0)
        return nondominated_points(rays[valid] * predictions[valid, None])
