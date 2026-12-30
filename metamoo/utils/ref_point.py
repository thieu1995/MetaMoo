"""Simplex directions and perpendicular-distance association."""

from itertools import combinations
from math import comb

import numpy as np


def generate_reference_points(n_objs, n_divisions):
    """Enumerate weak compositions of the division count by stars and bars."""
    if n_objs < 2 or n_divisions < 1:
        raise ValueError("Need at least two objectives and one division")
    end = n_divisions + n_objs - 1
    return (
        np.array([np.diff((-1,) + cuts + (end,)) - 1 for cuts in combinations(range(end), n_objs - 1)])
        / n_divisions
    )


def associate_with_reference_points(pop_objs, ref_points):
    """Associate translated, scaled objectives with their nearest reference lines."""
    sizes = np.linalg.norm(ref_points, axis=1)
    if np.any(sizes == 0):
        raise ValueError("Reference directions must be nonzero")
    directions = ref_points / sizes[:, None]
    projections = np.dot(pop_objs, directions.T)
    closest = np.argmax(np.abs(projections), axis=1)
    residual = pop_objs - projections[np.arange(len(closest)), closest, None] * directions[closest]
    return closest, np.linalg.norm(residual, axis=1)


def reference_directions(n_objs, n_divisions, ref_dirs, pop_size):
    """Validate user-supplied directions or build the requested simplex lattice."""
    if ref_dirs is None:
        if n_divisions is None:
            n_divisions = 10
            while n_divisions > 1 and comb(n_objs + n_divisions - 1, n_divisions) > max(100, pop_size):
                n_divisions -= 1
        return generate_reference_points(n_objs, n_divisions)
    points = np.asarray(ref_dirs, dtype=float)
    if (
        points.ndim != 2
        or not len(points)
        or points.shape[1] != n_objs
        or not np.isfinite(points).all()
        or (points < 0).any()
        or (points.sum(axis=1) <= 0).any()
    ):
        raise ValueError("ref_dirs must have one nonnegative, nonzero direction per row and n_objs columns")
    return points / points.sum(axis=1, keepdims=True)


def intercept_scale(costs, ideal=None, previous=None):
    """Fit the hyperplane through ASF extremes and return positive axis scales."""
    costs = np.asarray(costs, dtype=float)
    origin = costs.min(axis=0) if ideal is None else ideal
    shifted = costs - origin
    m = costs.shape[1]
    weights = np.maximum(np.eye(m), 1e-6)
    search = shifted if previous is None else shifted / np.where(previous > 0, previous, 1)
    extremes = shifted[[np.argmin(np.max(search / w, axis=1)) for w in weights]]
    span = np.abs(shifted).max(axis=0)
    scale = span
    try:
        inverse = np.linalg.solve(extremes, np.ones(m))
        if np.isfinite(inverse).all() and (inverse >= np.finfo(float).tiny).all():
            intercepts = 1 / inverse
            if (intercepts >= span * 1e-12).all():
                scale = intercepts
    except np.linalg.LinAlgError:
        pass
    return np.where(scale > 0, scale, 1)


def normalized_intercepts(costs, ideal=None):
    """Translate to the ideal and scale by fitted axis intercepts."""
    costs = np.asarray(costs, dtype=float)
    origin = costs.min(axis=0) if ideal is None else ideal
    return (costs - origin) / intercept_scale(costs, origin)


def simplex_design(n_objs, size, ref_dirs=None):
    """An exact-size lattice, thinned by greedy maximin distance when necessary."""
    if ref_dirs is not None:
        points = reference_directions(n_objs, None, ref_dirs, size)
        if len(points) != size:
            raise ValueError("Direction count must equal the requested size")
        return points
    if size < 1:
        raise ValueError("At least one direction is required")
    if size == 1:
        return np.full((1, n_objs), 1 / n_objs)
    if size <= n_objs:
        return np.eye(size, n_objs)
    h = 1
    while comb(h + n_objs - 1, n_objs - 1) < size:
        h += 1
    points = generate_reference_points(n_objs, h)
    if len(points) == size:
        return points
    keep = [0]
    distances = np.full(len(points), np.inf)
    while len(keep) < size:
        distances = np.minimum(distances, np.sum((points - points[keep[-1]]) ** 2, axis=1))
        keep.append(distances.argmax())
    return points[keep]
