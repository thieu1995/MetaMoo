"""Minimization box volumes for environmental and infill selection."""

import numpy as np


def reference_margin(values, fraction=0.1):
    largest = values.max(axis=0)
    span = np.ptp(values, axis=0)
    return largest + fraction * np.where(span > 0, span, np.maximum(1, np.abs(largest)))


def hypervolume(values, ref):
    """Exact union volume by dimension sweep for small objective counts."""
    x = values[(values < ref).all(axis=1)]
    if not len(x):
        return 0.0
    if x.shape[1] == 1:
        return ref[0] - x.min()
    x = x[np.argsort(x[:, 0])]
    widths = np.diff(np.r_[x[:, 0], ref[0]])
    if x.shape[1] == 2:
        return widths @ (ref[1] - np.minimum.accumulate(x[:, 1]))
    return sum(widths[i] * hypervolume(x[: i + 1, 1:], ref[1:]) for i in np.flatnonzero(widths))


def improvement(point, values, ref, samples=None):
    """Exclusive volume of the candidate's box against an existing set."""
    if (point >= ref).any() or (values <= point).all(axis=1).any():
        return 0.0
    volume = np.prod(ref - point)
    if samples is not None:
        sites = point + (ref - point) * samples
        novel = np.ones(len(sites), bool)
        for row in values:
            novel &= ~(row <= sites).all(axis=1)
        return volume * novel.mean()
    return max(0.0, volume - hypervolume(np.maximum(values, point), ref))


def exclusive_contributions(values, ref, rng, samples=10000):
    """Volume covered by exactly one point. Use common samples above 3D."""
    if values.shape[1] <= 3:
        return np.asarray([improvement(p, np.delete(values, i, axis=0), ref) for i, p in enumerate(values)])
    lower = values.min(axis=0)
    if np.any(ref <= lower):
        return np.zeros(len(values))
    count = np.zeros(len(values), int)
    for start in range(0, samples, 1024):
        points = rng.uniform(lower, ref, size=(min(samples - start, 1024), len(ref)))
        covered = np.ones((len(values), len(points)), bool)
        for j, col in enumerate(values.T):
            covered &= col[:, None] <= points[:, j]
        count += covered[:, covered.sum(axis=0) == 1].sum(axis=1)
    return count * np.prod(ref - lower) / samples
