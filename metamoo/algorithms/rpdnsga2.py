"""Reference point dominance with regional PBI competition."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, peel
from metamoo.utils.pareto import dominance_matrix
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize, unit


class RPDNSGA2(RankedGA):
    def __init__(self, *args, ref_dirs=None, penalty=5.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= penalty < np.inf:
            raise ValueError("penalty must be finite and nonnegative")
        self.ref_dirs, self.penalty = ref_dirs, penalty

    def post_initialization_hook(self):
        self.directions = unit(simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs))
        super().post_initialization_hook()

    def ranking(self, f, epoch):
        x = normalize(f)
        rel = dominance_matrix(x)
        first = np.flatnonzero(~rel.any(axis=0))
        extremes = first[x[first].argmax(axis=0)]
        projections = np.dot(x, self.directions.T)
        labels = projections.argmax(axis=1)
        along = projections.max(axis=1)
        across = np.linalg.norm(x - along[:, None] * self.directions[labels], axis=1)
        along[extremes] = across[extremes] = 0.0
        pbi = along + self.penalty * across

        def choose(ids):
            best = np.full(len(self.directions), np.inf)
            np.minimum.at(best, labels[ids], pbi[ids])
            return ids[pbi[ids] == best[labels[ids]]]

        return peel(rel, choose), -across
