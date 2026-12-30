"""Reference vector association, spacing and adaptation."""

import numpy as np

from metamoo.utils.selection import angles


def vector_scores(values, vectors, penalty):
    """Return angular associations and angle-penalized distances."""
    spacing = angles(vectors, vectors)
    np.fill_diagonal(spacing, np.inf)
    gamma = np.maximum(spacing.min(axis=1), 1e-12)
    shifted = values - values.min(axis=0)
    phi = angles(shifted, vectors)
    labels = phi.argmin(axis=1)
    score = (1 + penalty * phi[np.arange(len(values)), labels] / gamma[labels]) * np.linalg.norm(
        shifted, axis=1
    )
    return labels, score


def adapt_vectors(vectors, values):
    span = np.ptp(values, axis=0)
    return vectors * np.where(span > 0, span, 1.0)
