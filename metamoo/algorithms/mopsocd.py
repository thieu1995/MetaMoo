"""Crowding distance MOPSO of Raquel and Naval."""

import numpy as np

from metamoo.algorithms._swarm import ArchiveSwarm
from metamoo.utils.distance import calculate_crowding_distance


class MOPSOCD(ArchiveSwarm):
    def __init__(
        self,
        epoch,
        pop_size,
        *,
        tail=0.1,
        mutation_fraction=0.5,
        inertia_weight=0.4,
        c1=1.0,
        c2=1.0,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, inertia_weight, c1, c2, **kwargs)
        if not 0 < tail <= 1 or not 0 <= mutation_fraction <= 1:
            raise ValueError("Expected tail in (0, 1] and mutation_fraction in [0, 1]")
        self.tail = tail
        self.mutation_fraction = mutation_fraction

    def update_archive(self, candidates):
        front = self.find_extreme_points((self.archive or []) + list(candidates))
        while True:
            distances = calculate_crowding_distance(front)
            order = np.argsort(-distances, kind="stable")
            if len(front) <= self.pop_size:
                self.archive = [front[i] for i in order]
                return
            n = int(np.ceil(self.tail * len(front)))
            front.pop(self.generator.choice(order[-n:]))

    def leader_indices(self):
        return self.generator.integers(int(np.ceil(self.tail * len(self.archive))), size=self.pop_size)

    def update_personal_best(self, leaders, best, candidate):
        return candidate if self.dominates(candidate, best) else best

    def move(self, x, epoch):
        y = super().move(x, epoch)
        t = epoch - 1
        if t < self.epoch * self.mutation_fraction:
            scale = (1 - t / (self.epoch * self.mutation_fraction)) ** 1.5
            rows = np.flatnonzero(self.generator.random(len(y)) < scale)
            dims = self.generator.integers(y.shape[1], size=len(rows))
            lo, hi = self.problem.lb[dims], self.problem.ub[dims]
            radius = (hi - lo) * scale / 2
            old = y[rows, dims]
            y[rows, dims] = self.generator.uniform(np.maximum(lo, old - radius), np.minimum(hi, old + radius))
        return y
