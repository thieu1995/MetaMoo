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
