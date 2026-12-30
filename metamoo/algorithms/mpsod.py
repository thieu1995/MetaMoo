"""Decomposition by regional classification with hybrid PSO and DE."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.cmopso import CompetitiveSwarm
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def merit(delta, w):
    norm = np.linalg.norm(delta, axis=1)
    return np.divide(delta @ w, norm**1.2, where=norm > 0, out=np.full(len(delta), np.inf))


class RegionalSwarm(CompetitiveSwarm):
    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.w = unit(simplex_design(self.problem.n_objs, self.pop_size))
        self.ideal = self.pop.get_costs().min(axis=0)
        self.classify(self.pop.agents, self.velocities)

    def classify(self, pool, velocity):
        f = Population(pool).get_costs()
        self.ideal = np.minimum(self.ideal, f.min(axis=0))
        delta = f - self.ideal
        labels = np.dot(delta, self.w.T).argmax(axis=1)
        agents = []
        v = np.zeros((self.pop_size, self.problem.n_dims))
        for i, w in enumerate(self.w):
            region = np.flatnonzero(labels == i)
            if not len(region):
                agents.append(self.make_agent(self.problem.generate_solution()))
                continue
            nd = region[rank_agents([pool[j] for j in region], limit=1)[0]]
            best = nd[merit(delta[nd], w).argmax()]
            agents.append(pool[best])
            v[i] = velocity[best]
        self.pop, self.velocities = Population(agents), v
        self.ideal = np.minimum(self.ideal, self.pop.get_costs().min(axis=0))


class MPSOD(RegionalSwarm):
    @property
    def initial_size(self):
        return 2 * self.pop_size

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.near = cdist(self.w, self.w).argsort(axis=1)[:, : int(np.ceil(self.pop_size / 10))]

    def evolve(self, epoch):
        rng = self.generator
        n = self.pop_size
        delta = self.pop.get_costs() - self.ideal
        parents = tournaments(rng, -calculate_crowding_distance(delta), n)
        p, g = [], []
        for region in self.near:
            group = region if rng.random() < 0.9 else np.arange(n)
            p.append(rng.choice(group))
            g.append(group[merit(delta[group], self.w[group].mean(axis=0)).argmax()])
        points = self.pop.get_solutions()
        x = points[parents]
        v = self.velocities[parents]
        active = rng.random(n) < 0.5
        r, s = rng.random((2, n, 1))
        proposal = (0.9 - 0.8 * epoch / self.epoch) * v + 2 * r * (points[p] - x) + 2 * s * (points[g] - x)
        v[active] = proposal[active]
        y = x + v
        y = np.where((y < self.problem.lb) | (y > self.problem.ub), x, y)
        de = x + 0.5 * (rng.random(x.shape) < 0.5) * (points[g] - points[p])
        y[~active] = de[~active]
        children = self.make_agents(self.mutator.batch(y))
        self.classify(self.pop.agents + children, np.vstack((self.velocities, v)))
