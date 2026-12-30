"""Multi-strategy multiobjective particle swarm optimizer."""

import numpy as np

from metamoo.algorithms.mpsod import RegionalSwarm
from metamoo.core.crossover import SBXCrossover
from metamoo.core.prototype import Population


class MMOPSO(RegionalSwarm):
    def __init__(self, *args, local_probability=0.7, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= local_probability <= 1:
            raise ValueError("local_probability must be in [0, 1]")
        self.local_probability = local_probability

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.crossover = SBXCrossover(self.problem.lb, self.problem.ub)
        self.crossover.generator = self.generator
        self.update_archive(self.pop.agents)

    def update_archive(self, candidates):
        self.ideal = np.minimum(self.ideal, Population(candidates).get_costs().min(axis=0))
        front = self.find_extreme_points((self.archive or []) + candidates)
        self.archive = self.sort_pop_by_crowding_distance(front)[: self.pop_size]

    def guides(self):
        delta = Population(self.archive).get_costs() - self.ideal
        idx = self.generator.integers(len(self.archive), size=self.pop_size)
        for i in np.flatnonzero(self.generator.random(self.pop_size) < self.local_probability):
            w = self.w[i]
            along = delta @ w
            idx[i] = np.argmin(along + 5 * np.linalg.norm(delta - along[:, None] * w, axis=1))
        return idx

    def evolve(self, epoch):
        rng = self.generator
        x = self.pop.get_solutions()
        target = Population(self.archive).get_solutions()[self.guides()]
        w, r, c = rng.random((3, len(x), 1))
        self.velocities = (0.1 + 0.4 * w) * self.velocities + (1.5 + 0.5 * c) * r * (target - x)
        self.pop = Population(self.make_agents(x + self.velocities))
        self.update_archive(self.pop.agents)
        archive = Population(self.archive).get_solutions()
        mates = rng.integers((len(archive) + 1) // 2, size=len(archive))
        trials = self.crossover.batch(archive, archive[mates])
        self.update_archive(self.make_agents(self.mutator.batch(trials)))
