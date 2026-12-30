"""Particle swarms with synchronous updates and a separate leader archive."""

import numpy as np

from metamoo.algorithms.mopso import MOPSO
from metamoo.core.prototype import Population


class ArchiveSwarm(MOPSO):
    def post_initialization_hook(self):
        self.velocities = np.zeros_like(self.pop.get_solutions(), dtype=float)
        self.pop_local = self.pop.copy()
        self.update_archive(self.pop.agents)

    def leader_indices(self):
        raise NotImplementedError

    def speed(self, x, personal, leaders, epoch):
        r1, r2 = self.generator.random((2, len(x), 1))
        return (
            self.inertia_weight * self.velocities
            + self.c1 * r1 * (personal - x)
            + self.c2 * r2 * (leaders - x)
        )

    def move(self, x, epoch):
        raw = x + self.velocities
        lb, ub = self.problem.lb, self.problem.ub
        self.velocities[(raw < lb) | (raw > ub)] *= -1
        return np.clip(raw, lb, ub)

    def update_personal_best(self, leaders, best, candidate):
        if self.dominates(candidate, best):
            return candidate
        if self.dominates(best, candidate):
            return best
        return candidate if self.generator.random() < 0.5 else best

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        leaders = Population(self.archive).get_solutions()[self.leader_indices()]
        self.velocities = self.speed(x, self.pop_local.get_solutions(), leaders, epoch)
        children = self.make_agents(self.move(x, epoch))
        self.pop_local = Population(
            [self.update_personal_best(self.archive, p, c) for p, c in zip(self.pop_local.agents, children)]
        )
        self.pop = Population(children)
        self.update_archive(children)
