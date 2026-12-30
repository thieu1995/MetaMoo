"""Vector angle evolutionary algorithm."""

import numpy as np

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.utils.selection import normalize, unit


def angle_selection(values, locked, n):
    x = normalize(values)
    fitness = x.sum(axis=1)
    rays = unit(x)
    distances = np.arccos(np.clip(np.dot(rays, rays.T), -1.0, 1.0))
    chosen = np.arange(len(x)) < locked
    if not locked:
        initial = np.r_[rays.argmax(axis=0), np.argsort(fitness, kind="stable")[: x.shape[1]]]
        chosen[list(dict.fromkeys(initial))[:n]] = True
    for _ in range(n - chosen.sum()):
        active = np.flatnonzero(chosen)
        left = np.flatnonzero(~chosen)
        nearest = distances[np.ix_(left, active)].min(axis=1)
        picked = left[nearest.argmax()]
        chosen[picked] = True
        if chosen.all():
            break
        left = np.flatnonzero(~chosen)
        active = np.flatnonzero(chosen)
        angles = distances[np.ix_(left, active)]
        i, j = np.unravel_index(angles.argmin(), angles.shape)
        candidate, incumbent = left[i], active[j]
        if (
            incumbent >= locked
            and angles[i, j] < np.pi / (2 * (n + 1))
            and fitness[candidate] < fitness[incumbent]
        ):
            chosen[incumbent] = False
            chosen[candidate] = True
    return np.flatnonzero(chosen)


class VaEA(NSGA1):
    """Use maximum nearest angle for selection and minimum angle for replacement."""

    def survivors(self, pool, fronts):
        ids = np.concatenate(fronts)
        x = np.array([pool[i].costs for i in ids])
        keep = angle_selection(x, len(ids) - len(fronts[-1]), self.pop_size)
        return [pool[ids[i]] for i in keep]
