"""Helpers for comparing heterogeneous constraint residuals."""

import numpy as np


def normalized_violations(residuals):
    positive = np.maximum(np.asarray(residuals, float), 0)
    scale = positive.max(axis=0)
    return positive / np.where(scale > 0, scale, 1)


def mean_violation(residuals):
    scaled = normalized_violations(residuals)
    return scaled.sum(axis=1) / max(1, scaled.shape[1])
