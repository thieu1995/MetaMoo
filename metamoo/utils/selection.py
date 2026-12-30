"""Numerically safe geometry and region-based environmental selection."""

import numpy as np


def normalize(values):
    """Column-wise range normalization. Constant objectives map to zero."""
    values = np.asarray(values, dtype=float)
    span = np.ptp(values, axis=0)
    return (values - values.min(axis=0)) / np.where(span > 0, span, 1)


def unit(rows):
    """Normalize rows to unit length, leaving the origin at zero."""
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.where(norms > 0, norms, 1)


def angles(x, y):
    return np.arccos(np.clip(np.dot(unit(x), unit(y).T), -1, 1))


def region_rounds(labels, score, size):
    """Prefer one candidate per occupied region, then repeat by increasing score."""
    order = np.argsort(score, kind="stable")
    depth = np.zeros(len(labels), int)
    counts = {}
    for i in order:
        key = labels[i]
        depth[i] = counts.get(key, 0)
        counts[key] = depth[i] + 1
    return np.lexsort((score, depth))[:size]
