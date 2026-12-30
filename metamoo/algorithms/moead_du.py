"""Distance-based updates in MOEA/D (Yuan et al., 2016)."""

import numpy as np

from metamoo.algorithms.moead import LimitedMOEAD
from metamoo.utils.ref_point import intercept_scale
from metamoo.utils.selection import unit


class MOEADDU(LimitedMOEAD):
    """Determine the replacement set from the trial's location in objective space."""

    def __init__(self, epoch, pop_size, *, k=5, **kwargs):
        super().__init__(epoch, pop_size, max_replacements=1, aggregation="inverse", **kwargs)
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = min(k, pop_size)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.axis_scale = np.ptp(self.costs, axis=0)
        self.lines = unit(self.weights)

    def pre_evolve_hook(self, epoch):
        self.axis_scale = intercept_scale(self.costs, self.ideal, self.axis_scale)

    def propose(self, i, indices):
        return self.offspring([self.pop.agents[i], self.pop.agents[indices[0]]])

    def nearest(self, values):
        x = (values - self.ideal) / self.axis_scale
        residual = x - (self.lines @ x)[:, None] * self.lines
        return np.argsort(np.linalg.norm(residual, axis=1), kind="stable")[: self.k]

    def scalarize(self, values, indices):
        return np.max(
            np.abs(values - self.ideal) / self.axis_scale / self._positive_weights[indices], axis=-1
        )

    def replacements(self, child, indices):
        return super().replacements(child, self.nearest(child.costs))
