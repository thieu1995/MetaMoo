"""Independent convergence and diversity stages (Sun et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def subspace(x, variance):
    center = x.mean(0)
    _, s, basis = np.linalg.svd(x - center, full_matrices=False)
    energy = np.cumsum(s**2)
    count = 1 + np.searchsorted(energy, variance * energy[-1])
    return center, basis[:count]


class MaOEAIT(GeneticOptimizer):
    """Learn a low-dimensional affine model and solve angular subproblems."""

    def __init__(self, epoch, pop_size, *, line_steps=5, variance=0.999, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(line_steps, int) or line_steps < 1 or not 0 < variance <= 1:
            raise ValueError("Use positive line_steps and variance in (0,1]")
        self.line_steps, self.variance = line_steps, variance

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)
        self.samples = []

    def project(self, x):
        return np.clip(
            self.center + np.dot(np.dot(x - self.center, self.basis.T), self.basis),
            self.problem.lb,
            self.problem.ub,
        )

    def search_line(self, ray):
        n = self.pop_size
        x = self.generator.uniform(self.problem.lb, self.problem.ub, (n, self.problem.n_dims))
        group = Population(self.make_agents(self.project(x)))
        for _ in range(self.line_steps):
            f = group.get_costs()
            i, j = tournaments(self.generator, -unit(f) @ ray, 2 * n).reshape(2, n)
            x = group.get_solutions()
            trial = self.mutator.batch(self.crossover.batch(x[i], x[j]))
            pool = Population(group.agents + self.make_agents(self.project(trial)))
            costs = pool.get_costs()
            order = np.lexsort((np.linalg.norm(costs, axis=1), -unit(costs) @ ray, pool.get_cv()))
            group = Population([pool.agents[k] for k in order[:n]])
        return group.agents[0]

    def evolve(self, epoch):
        sequence = np.vstack((self.weights, self.weights[::-1]))
        ray = sequence[(epoch - 1) % len(sequence)]
        parents = tournaments(self.generator, self.pop.get_costs() @ ray, 2 * self.pop_size)
        pool = self.pop.agents + self.children(*parents.reshape(2, -1))
        fronts = rank_agents(pool, self.pop_size)
        selected = [pool[i] for row in fronts for i in sorted(row, key=lambda i: pool[i].costs @ ray)]
        self.pop = Population(selected[: self.pop_size])
        all_points = self.samples + self.pop.agents
        self.samples = [all_points[i] for i in rank_agents(all_points, 1)[0]]
        if epoch == self.epoch:
            x = np.unique([a.solution for a in self.samples], axis=0)
            self.center, self.basis = subspace(x, self.variance)
            endpoints = np.array([self.search_line(v).costs for v in np.eye(self.problem.n_objs)])
            rays = endpoints.min(0) + self.weights * np.ptp(endpoints, axis=0)
            self.pop = Population([self.search_line(v) for v in rays])
