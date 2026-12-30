"""Weighted multi-swarm extension of gradient-based PSO."""

import numpy as np

from metamoo.algorithms._swarm import ArchiveSwarm
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design


class GPSOM(ArchiveSwarm):
    def __init__(
        self, epoch, pop_size, *, swarm_size=20, steps=4, inertia_weight=0.4, c1=1.0, c2=1.0, **kwargs
    ):
        super().__init__(epoch, pop_size, inertia_weight, c1, c2, **kwargs)
        if any(not isinstance(k, int) or k < 1 for k in (swarm_size, steps)):
            raise ValueError("Expected positive swarm_size and steps")
        self.swarm_size, self.steps = swarm_size, steps

    @property
    def initial_size(self):
        return self.pop_size * self.swarm_size

    def gradient(self, agent, w):
        x = agent.solution
        h = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))
        lo, hi = self.problem.lb, self.problem.ub
        h = np.where(hi - x >= x - lo, np.minimum(h, hi - x), -np.minimum(h, x - lo))
        active = np.flatnonzero(h)
        grad = np.zeros(len(x))
        if len(active):
            probes = np.tile(x, (len(active), 1))
            probes[np.arange(len(active)), active] += h[active]
            neighbors = Population(self.make_agents(probes))
            delta = (
                neighbors.get_cv() - agent.cv if agent.cv > 0 else (neighbors.get_costs() - agent.costs) @ w
            )
            grad[active] = delta / h[active]
        return grad

    def refine(self, agent, w):
        step = 1.0
        grad = self.gradient(agent, w)
        for iteration in range(self.steps):
            trial = self.make_agent(agent.solution - step * grad)
            dx = trial.solution - agent.solution
            agent = trial
            if iteration + 1 == self.steps or np.linalg.norm(dx) <= 1e-3:
                break
            updated = self.gradient(trial, w)
            diff = updated - grad
            if diff @ diff > 1e-24:
                step = abs(dx @ diff) / (diff @ diff)
            grad = updated
        return agent

    def guides(self):
        groups = []
        for i, w in enumerate(self.w):
            start = i * self.swarm_size
            front = self.find_extreme_points(self.swarm.agents[start : start + self.swarm_size])
            groups.append(self.refine(min(front, key=lambda a: a.costs @ w), w))
        return Population(groups)

    def post_initialization_hook(self):
        self.w = simplex_design(self.problem.n_objs, self.pop_size)
        self.swarm = self.pop
        self.velocities = np.zeros_like(self.swarm.get_solutions(), dtype=float)
        self.pop_local = self.swarm.copy()
        self.pop = self.guides()

    def evolve(self, epoch):
        x = self.swarm.get_solutions()
        leaders = np.repeat(self.pop.get_solutions(), self.swarm_size, axis=0)
        self.velocities = self.speed(x, self.pop_local.get_solutions(), leaders, epoch)
        children = self.make_agents(self.move(x, epoch))
        self.pop_local = Population(
            [self.update_personal_best(None, a, b) for a, b in zip(self.pop_local.agents, children)]
        )
        self.swarm = Population(children)
        self.pop = self.guides()
