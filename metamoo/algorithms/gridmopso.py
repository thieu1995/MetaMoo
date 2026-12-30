"""Repository-based particle swarm with adaptive objective grids."""

import numpy as np

from metamoo.algorithms._swarm import ArchiveSwarm
from metamoo.core.prototype import Population
from metamoo.utils.grid import cells, thin


class GridMOPSO(ArchiveSwarm):
    def __init__(self, epoch, pop_size, *, divisions=10, inertia_weight=0.4, c1=1.0, c2=1.0, **kwargs):
        super().__init__(epoch, pop_size, inertia_weight, c1, c2, **kwargs)
        if not isinstance(divisions, int) or divisions < 1:
            raise ValueError("divisions must be a positive integer")
        self.divisions = divisions

    def update_archive(self, candidates):
        self.archive = self.find_extreme_points((self.archive or []) + list(candidates))
        if len(self.archive) > self.pop_size:
            groups = cells(Population(self.archive).get_costs(), self.divisions)
            self.archive = [self.archive[i] for i in thin(groups, self.pop_size, self.generator)]

    def leader_indices(self):
        groups = cells(Population(self.archive).get_costs(), self.divisions)
        weights = 1.0 / np.array([len(g) for g in groups])
        choices = self.generator.choice(len(groups), self.pop_size, p=weights / weights.sum())
        return [self.generator.choice(groups[i]) for i in choices]
