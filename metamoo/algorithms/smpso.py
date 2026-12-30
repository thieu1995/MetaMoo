"""Speed-constrained multiobjective particle swarm."""

import numpy as np

from metamoo.algorithms._swarm import ArchiveSwarm
from metamoo.core.mutator import PolynomialMutator
from metamoo.utils.distance import calculate_crowding_distance


def constriction(phi):
    rho = np.maximum(phi, 4.0)
    return 2 / (rho - 2 + np.sqrt(rho * (rho - 4)))


class SMPSO(ArchiveSwarm):
    def __init__(
        self,
        epoch,
        pop_size,
        *,
        mutation_fraction=0.15,
        seed=None,
        repairer=None,
        verbose=False,
        save_history=False,
    ):
        super().__init__(
            epoch, pop_size, seed=seed, repairer=repairer, verbose=verbose, save_history=save_history
        )
        if not 0 <= mutation_fraction <= 1:
            raise ValueError("mutation_fraction must be in [0, 1]")
        self.mutation_fraction = mutation_fraction

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.mutator = PolynomialMutator(self.problem.lb, self.problem.ub)
        self.mutator.generator = self.generator

    def leader_indices(self):
        d = calculate_crowding_distance(self.archive)
        i, j = self.generator.integers(len(d), size=(2, self.pop_size))
        return np.where(d[i] >= d[j], i, j)

    def speed(self, x, personal, leaders, epoch):
        w, r1, r2, c1, c2 = self.generator.random((5, len(x), 1))
        c1 += 1.5
        c2 += 1.5
        v = (0.1 + 0.4 * w) * self.velocities + c1 * r1 * (personal - x) + c2 * r2 * (leaders - x)
        limit = (self.problem.ub - self.problem.lb) * 0.5
        return np.clip(v * constriction(c1 + c2), -limit, limit)

    def move(self, x, epoch):
        lb, ub = self.problem.lb, self.problem.ub
        y = x + self.velocities
        self.velocities[(y < lb) | (y > ub)] *= 0.001
        y = np.clip(y, lb, ub)
        active = self.generator.random(len(x)) < self.mutation_fraction
        y[active] = self.mutator.batch(y[active])
        return y

    def update_personal_best(self, leaders, best, candidate):
        if self.dominates(best, candidate) or (
            best.cv == candidate.cv and np.array_equal(best.costs, candidate.costs)
        ):
            return best
        return candidate
