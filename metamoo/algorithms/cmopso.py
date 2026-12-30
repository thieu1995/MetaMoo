"""Competitive multiobjective particle swarm."""

import numpy as np

from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import unit


class CompetitiveSwarm(Optimizer):
    def __init__(self, epoch, pop_size, *, seed=None, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self.epoch, self.pop_size = epoch, pop_size

    def post_initialization_hook(self):
        self.velocities = np.zeros_like(self.pop.get_solutions(), dtype=float)
        self.mutator = PolynomialMutator(self.problem.lb, self.problem.ub)
        self.mutator.generator = self.generator

    def select(self, pool, velocities, indices):
        self.pop = Population([pool[i] for i in indices])
        self.velocities = velocities[indices]


class CMOPSO(CompetitiveSwarm):
    def __init__(self, *args, elite_size=10, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(elite_size, int) or elite_size < 2:
            raise ValueError("elite_size must be at least two")
        self.elite_size = elite_size

    def leaders(self):
        f = self.pop.get_costs()
        order = []
        for ids in rank_agents(self.pop.agents):
            order.extend(np.array(ids)[np.argsort(-calculate_crowding_distance(f[ids]))])
            if len(order) >= self.elite_size:
                break
        elite = np.asarray(order[: self.elite_size])
        a, b = np.array([self.generator.choice(elite, 2, replace=False) for _ in f]).T
        u = unit(f)
        return np.where((u * (u[a] - u[b])).sum(axis=1) >= 0, a, b)

    def survival(self, pool):
        fronts = rank_agents(pool, self.pop_size)
        f = Population(pool).get_costs()
        span = np.ptp(f[fronts[0]], axis=0)
        last = np.asarray(fronts[-1])
        chosen = [i for front in fronts[:-1] for i in front]
        d = SPEA2.distances(f[last] / np.where(span > 0, span, 1))
        np.fill_diagonal(d, np.inf)
        retain = SPEA2.survivors(np.zeros(len(last)), d, self.pop_size - len(chosen))
        return chosen + list(last[retain])

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        r, s = self.generator.random((2, *x.shape))
        v = r * self.velocities + s * (x[self.leaders()] - x)
        children = self.make_agents(self.mutator.batch(x + v))
        pool = self.pop.agents + children
        self.select(pool, np.vstack((self.velocities, v)), self.survival(pool))
