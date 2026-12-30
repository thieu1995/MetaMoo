"""Multiobjective steepest descent (Liu and Reynolds)."""

import numpy as np
from scipy.optimize import minimize

from metamoo.algorithms._gradient import jacobian
from metamoo.algorithms.bico import truncate_by_distance
from metamoo.core.optimizer import Optimizer
from metamoo.utils.selection import unit


def descent(j):
    """Negative unit vector toward the closest gradient hull point, or zero."""
    scale = np.linalg.norm(j, axis=1).max()
    x = j / max(scale, 1e-15)
    if len(x) == 1:
        g = x[0]
    elif len(x) == 2:
        v = x[1] - x[0]
        g = x[0] + v * np.clip(-x[0] @ v / max(v @ v, 1e-30), 0, 1)
    else:
        gram = np.dot(x, x.T)
        result = minimize(
            lambda w: 0.5 * w @ gram @ w,
            np.full(len(x), 1 / len(x)),
            jac=lambda w: gram @ w,
            bounds=[(0, 1)] * len(x),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            method="SLSQP",
            options={"ftol": 1e-13},
        )
        g = result.x @ x
    if np.linalg.norm(g) < 1e-10 or (x @ g).min() <= 0:
        return np.zeros(j.shape[1])
    return -unit(g)


class MOSD(Optimizer):
    """A population of common-descent trajectories sharing a step length."""

    def __init__(self, epoch, pop_size, *, step=0.1, **kwargs):
        super().__init__(**kwargs)
        if not 0 < step < np.inf:
            raise ValueError("step must be positive")
        self.epoch, self.pop_size, self.step = epoch, pop_size, step

    def post_initialization_hook(self):
        self.scale = self.step
        self.archive = self.find_extreme_points(self.pop.agents)

    def evolve(self, epoch):
        for i, a in enumerate(self.pop.agents):
            j = jacobian(self, a)
            direction = -unit(j.sum(0)) if a.cv else descent(j)
            trial = self.make_agent(a.solution + self.scale * direction)
            front = self.find_extreme_points(self.archive + [trial])
            self.archive = truncate_by_distance(front, self.pop_size).agents
            if trial.cv < a.cv or (trial.cv == a.cv and (trial.costs < a.costs).any()):
                self.pop.agents[i] = trial
                self.scale = min(self.step, 2 * self.scale)
            else:
                self.pop.agents[i] = self.archive[self.generator.integers(len(self.archive))]
                self.scale = max(self.step * 1e-12, self.scale / 2)
