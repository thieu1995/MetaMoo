"""Pareto-based bi-indicator infill on surrogate RVEA."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.krvea import KRVEA
from metamoo.utils.kriging import Kriging
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


def indicator_front(predicted, observed):
    combined = normalize(np.vstack((predicted, observed)))
    trials, known = np.split(combined, [len(predicted)])
    novelty = cdist(trials, known).min(axis=1)
    convergence = np.linalg.norm(trials, axis=1)
    return front_indices(np.column_stack((-novelty, convergence)), 1)[0]


class PBRVEA(KRVEA):
    """Replace the uncertainty switch with a two-indicator Pareto front."""

    def __init__(self, epoch, pop_size, *, inner=15, **kwargs):
        super().__init__(epoch, pop_size, inner=inner, **kwargs)

    @property
    def initial_size(self):
        return self.initial or self.pop_size

    def fit(self):
        x = np.array([a.solution for a in self.evaluated])
        f = np.array([a.costs for a in self.evaluated])
        return Kriging().fit(x, f)

    def infill(self, x, values, std):
        return x[indicator_front(values, self.pop.get_costs())]
