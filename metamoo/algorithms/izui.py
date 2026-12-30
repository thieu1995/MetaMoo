"""Adaptive weight optimization from Izui et al."""

import numpy as np
from scipy.optimize import linprog

from metamoo.algorithms._gradient import jacobian
from metamoo.core.optimizer import Optimizer


def coefficients(f, i):
    """Find a supporting nonnegative weight vector with all aggregated costs at least one."""
    values = f + np.where(f.min(0) <= 0, 1 - f.min(0), 0)
    result = linprog(values[i], A_ub=-values, b_ub=-np.ones(len(f)), bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


class Izui(Optimizer):
    """Adaptive scalarization and a box-constrained linearized step."""

    def __init__(self, epoch, pop_size, *, move=0.05, **kwargs):
        super().__init__(**kwargs)
        if not 0 < move <= 1:
            raise ValueError("move must be in (0,1]")
        self.epoch, self.pop_size, self.move = epoch, pop_size, move

    def evolve(self, epoch):
        for i, a in enumerate(self.pop.agents):
            w = coefficients(self.pop.get_costs(), i)
            j = jacobian(self, a)
            grad = j.sum(0) if a.cv else w @ j
            step = self.move * (self.problem.ub - self.problem.lb)
            trial = self.make_agent(a.solution - step * np.sign(grad))
            if trial.cv < a.cv or (trial.cv == a.cv and trial.costs @ w < a.costs @ w):
                self.pop.agents[i] = trial
