"""Differential evolution with conjugate gradient trajectories (Tian et al.)."""

import numpy as np

from metamoo.algorithms._gradient import conjugate, jacobian
from metamoo.algorithms.bico import truncate_by_distance
from metamoo.core.optimizer import Optimizer
from metamoo.utils.ref_point import simplex_design


def conflicts(j):
    return (j < 0).any(0) & (j > 0).any(0)


class MOCGDE(Optimizer):
    """Apply differential updates to variables with opposing sensitivities."""

    def __init__(self, epoch, pop_size, *, search_size=10, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(search_size, int) or search_size < 2:
            raise ValueError("search_size must be at least 2")
        self.epoch, self.pop_size, self.search_size = epoch, pop_size, search_size

    @property
    def initial_size(self):
        return min(self.search_size, self.pop_size)

    def post_initialization_hook(self):
        self.archive = self.pop.agents.copy()
        self.weights = simplex_design(self.problem.n_objs, self.initial_size)
        self.memory = [(None, None, 0)] * self.initial_size

    def evolve(self, epoch):
        trials = []
        rng = self.generator
        for i, a in enumerate(self.pop.agents):
            j = jacobian(self, a)
            mask = conflicts(j) if not a.cv else np.zeros(len(a.solution), bool)
            g = j.sum(0) if a.cv else self.weights[i] @ j
            prev, d, k = self.memory[i]
            direction = conjugate(g, prev if k else None, d)
            for step in range(10):
                move = direction.copy()
                if mask.any():
                    left, right = rng.integers(len(self.archive), size=2)
                    diff = self.archive[left].solution - self.archive[right].solution
                    move[mask] = diff[mask] * (rng.random(mask.sum()) < 1 / mask.sum())
                child = self.make_agent(a.solution + move * 0.5**step)
                trials.append(child)
                if child.cv < a.cv or (child.cv == a.cv and (child.costs < a.costs).all()):
                    self.pop.agents[i] = child
                    self.memory[i] = (g, direction, (k + 1) % len(g))
                    break
            else:
                self.pop.agents[i] = self.archive[rng.integers(len(self.archive))]
                self.memory[i] = (None, None, 0)
        front = self.find_extreme_points(self.archive + trials)
        self.archive = truncate_by_distance(front, self.pop_size).agents
