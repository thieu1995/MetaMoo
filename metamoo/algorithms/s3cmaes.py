"""Scalable small subpopulations for CMA-ES (Chen et al.)."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.cma import GaussianStrategy
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import angles


def blocks(variables, graph, limit):
    n, labels = connected_components(graph, directed=False)
    groups = [variables[labels == j] for j in range(n)]
    single = np.array([g[0] for g in groups if len(g) == 1], int)
    return [g for g in groups if len(g) > 1] + [single[i : i + limit] for i in range(0, len(single), limit)]


class S3CMAES(Optimizer):
    """Separate position search and covariance updates on interacting variable blocks."""

    def __init__(self, epoch, pop_size, *, probes=50, group_size=35, batch=16, position_steps=200, **kwargs):
        super().__init__(**kwargs)
        if (
            not all(isinstance(v, int) and v >= 1 for v in (probes, group_size, batch, position_steps))
            or min(probes, batch) < 2
        ):
            raise ValueError("Use positive counts and at least two probes and samples")
        self.epoch, self.pop_size = epoch, pop_size
        self.probes, self.group_size, self.batch, self.position_steps = (
            probes,
            group_size,
            batch,
            position_steps,
        )

    @property
    def initial_size(self):
        return min(self.pop_size, 5)

    def classify(self):
        lb, ub = self.problem.lb, self.problem.ub
        depths = []
        for j in range(len(lb)):
            trials = np.tile(lb + 0.2 * (ub - lb), (self.probes, 1))
            trials[:, j] = lb[j] + np.linspace(0.05, 0.95, self.probes) * (ub[j] - lb[j])
            depths.append(len(front_indices(Population(self.make_agents(trials)).get_costs())))
        self.positions = np.argsort(depths, kind="stable")[: min(len(lb) - 1, self.problem.n_objs - 1)]
        ids = np.setdiff1d(np.arange(len(lb)), self.positions)
        base = lb.copy()
        mid = (lb + ub) / 2
        base[self.positions] = mid[self.positions]
        f = self.make_agent(base).costs
        singles = np.tile(base, (len(ids), 1))
        singles[np.arange(len(ids)), ids] = mid[ids]
        values = Population(self.make_agents(singles)).get_costs()
        graph = np.zeros((len(ids), len(ids)), bool)
        for j in range(1, len(ids)):
            pairs = singles[:j].copy()
            pairs[:, ids[j]] = mid[ids[j]]
            combined = Population(self.make_agents(pairs)).get_costs()
            error = combined + f - values[:j] - values[j]
            scale = np.abs(combined) + abs(f) + abs(values[:j]) + abs(values[j])
            graph[j, :j] = (abs(error) > np.finfo(float).eps * np.sqrt(len(ids)) * scale).any(1)
        self.groups = blocks(ids, graph, self.group_size)

    def trim(self, pool):
        front = self.find_extreme_points(pool)
        if len(front) <= self.pop_size:
            return front
        f = Population(front).get_costs()
        ids = list(np.unique(angles(f, np.eye(f.shape[1])).argmin(0)))[: self.pop_size]
        d = cdist(f, f, "minkowski", p=0.5)
        while len(ids) < self.pop_size:
            gap = d[:, ids].min(1)
            gap[ids] = -1
            ids.append(gap.argmax())
        return [front[i] for i in ids]

    def reset_groups(self, agents):
        self.context = list(agents)
        self.local = [[GaussianStrategy(a.solution[g], self.batch, 0.1) for g in self.groups] for a in agents]
        self.last = np.full(len(agents), np.inf)
        self.stopped = np.zeros(len(agents), bool)

    def post_initialization_hook(self):
        self.classify()
        self.reset_groups(self.pop.agents)
        self.refined = False
        self.archive = self.trim(self.pop.agents)

    def evolve(self, epoch):
        candidates = []
        for i, strategies in enumerate(self.local):
            if self.stopped[i]:
                continue
            for j, (g, state) in enumerate(zip(self.groups, strategies)):
                x = np.tile(self.context[i].solution, (self.batch, 1))
                x[:, g] = state.sample(self.generator)
                trial = Population(self.make_agents(x))
                value = (trial.get_costs() ** 2).sum(1)
                ids = value.argsort()
                if state.update(trial.get_solutions()[ids][:, g]):
                    strategies[j] = GaussianStrategy(trial.agents[ids[0]].solution[g], self.batch, 0.1)
                self.context[i] = trial.agents[ids[0]]
                candidates.append(self.context[i])
            self.stopped[i] = abs(value.min() - self.last[i]) < 1e-10
            self.last[i] = value.min()
        self.archive = self.trim(self.archive + candidates)
        if self.stopped.all() or (not self.refined and epoch > 0.6 * self.epoch):
            self.refined = True
            for _ in range(self.position_steps):
                x = Population(self.archive).get_solutions()
                v = x[:, self.positions]
                offset = self.generator.permutation(v) - self.generator.permutation(v)
                x[:, self.positions] += 0.5 * offset * (self.generator.random(v.shape) < 0.2)
                self.archive = self.trim(self.archive + self.make_agents(x))
            self.reset_groups(self.archive)
        self.pop = Population(self.context.copy())
