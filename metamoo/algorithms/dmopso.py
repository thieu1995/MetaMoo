"""Decomposition-based multiobjective particle swarm."""

import numpy as np

from metamoo.algorithms._swarm import ArchiveSwarm
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


class DMOPSO(ArchiveSwarm):
    def __init__(
        self, epoch, pop_size, *, max_age=2, ref_dirs=None, inertia_weight=0.4, c1=1.0, c2=1.0, **kwargs
    ):
        super().__init__(epoch, pop_size, inertia_weight, c1, c2, **kwargs)
        if not isinstance(max_age, int) or max_age < 1:
            raise ValueError("max_age must be a positive integer")
        self.max_age, self.ref_dirs = max_age, ref_dirs

    def post_initialization_hook(self):
        self.directions = unit(simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs))
        self.ideal = self.pop.get_costs().min(axis=0)
        self.ages = np.zeros(self.pop_size, int)
        self.velocities = np.zeros_like(self.pop.get_solutions(), dtype=float)
        self.pop_local = self.pop.copy()
        self.leaders = self.pop.copy()

    def pbi(self, f, directions):
        delta = f - self.ideal
        along = (delta * directions).sum(axis=1)
        return along + 5 * np.linalg.norm(delta - along[:, None] * directions, axis=1)

    def assign(self, pool):
        f = Population(pool).get_costs()
        cv = Population(pool).get_cv()
        taken = np.zeros(len(pool), bool)
        guides = []
        for w in self.directions:
            score = self.pbi(f, w)
            i = np.lexsort((score, cv, taken))[0]
            taken[i] = True
            guides.append(pool[i])
        return Population(guides)

    def evolve(self, epoch):
        x, p = self.pop.get_solutions(), self.pop_local.get_solutions()
        g = self.leaders.get_solutions()[self.generator.permutation(self.pop_size)]
        reset = self.ages >= self.max_age
        self.velocities = self.speed(x, p, g, epoch)
        self.velocities[reset] = 0
        y = self.move(x, epoch)
        delta = g[reset] - p[reset]
        y[reset] = self.generator.normal(0.5 * delta, np.abs(delta))
        self.pop = Population(self.make_agents(y))
        f = self.pop.get_costs()
        self.ideal = np.minimum(self.ideal, f.min(axis=0))
        cv, old = self.pop.get_cv(), self.pop_local.get_cv()
        improves = self.pbi(f, self.directions) <= self.pbi(self.pop_local.get_costs(), self.directions)
        accept = reset | (cv < old) | ((cv == old) & improves)
        for i in np.flatnonzero(accept):
            self.pop_local.agents[i] = self.pop.agents[i]
        self.ages = np.where(accept, 0, self.ages + 1)
        self.leaders = self.assign(self.leaders.agents + self.pop.agents)
        self.archive = self.find_extreme_points(self.leaders.agents)
