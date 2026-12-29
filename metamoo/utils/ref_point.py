"""Simplex directions and perpendicular-distance association."""

from itertools import combinations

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
    projections = pop_objs @ directions.T
    closest = np.argmax(np.abs(projections), axis=1)
    residual = pop_objs - projections[np.arange(len(closest)), closest, None] * directions[closest]
    return closest, np.linalg.norm(residual, axis=1)
