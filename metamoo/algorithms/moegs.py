"""Evolutionary gradient search (Goh et al.)."""

import numpy as np

from metamoo.algorithms.bico import truncate_by_distance
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.selection import unit


class MOEGS(Optimizer):
    """Use a sample-based gradient to direct each individual's next trial."""

    def __init__(self, epoch, pop_size, *, samples=500, step=0.1, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(samples, int) or samples < 1 or not 0 < step < np.inf:
            raise ValueError("Use positive samples and step")
        self.epoch, self.pop_size, self.samples, self.step = epoch, pop_size, samples, step

    def refresh(self, agents):
        front = self.find_extreme_points((self.archive or []) + agents)
        self.archive = truncate_by_distance(front, self.pop_size).agents

    def post_initialization_hook(self):
        self.refresh(self.pop.agents)
        self.scale = self.step

    def evolve(self, epoch):
        rng = self.generator
        for i, a in enumerate(self.pop.agents):
            p = Population(
                self.make_agents(rng.normal(a.solution, self.scale, (self.samples, len(a.solution))))
            )
            self.refresh(p.agents)
            if a.cv:
                change = p.get_cv() - a.cv
            else:
                w = rng.dirichlet(np.ones(self.problem.n_objs), self.samples)
                change = ((p.get_costs() - a.costs) * w).sum(1)
            direction = unit(change @ (p.get_solutions() - a.solution))
            trial = self.make_agent(a.solution - self.scale * direction)
            if self.dominates(trial, a):
                self.pop.agents[i] = trial
                self.scale *= 1.8
            else:
                lost = self.dominates(a, trial)
                if lost:
                    self.scale /= 1.8
                self.pop.agents[i] = (
                    self.archive[rng.integers(len(self.archive))] if lost or rng.random() < 0.5 else trial
                )
            self.scale = float(np.clip(self.scale, 1e-4, 1.2))
            self.refresh([trial])
