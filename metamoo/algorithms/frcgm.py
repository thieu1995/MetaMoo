"""Fletcher–Reeves search on a simplex of scalarizations."""

import numpy as np

from metamoo.algorithms._gradient import conjugate, jacobian
from metamoo.core.optimizer import Optimizer
from metamoo.utils.ref_point import simplex_design


class FRCGM(Optimizer):
    """Independent projected conjugate-gradient searches with periodic restarts."""

    def __init__(self, epoch, pop_size, *, beta=0.6, sigma=0.4, **kwargs):
        super().__init__(**kwargs)
        if not 0 < beta < 1 or not 0 < sigma < 1:
            raise ValueError("beta and sigma must be in (0,1)")
        self.epoch, self.pop_size, self.beta, self.sigma = epoch, pop_size, beta, sigma

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)
        self.memory = [(None, None)] * self.pop_size

    def evolve(self, epoch):
        for i, (a, w) in enumerate(zip(self.pop.agents, self.weights)):
            j = jacobian(self, a)
            g = j.sum(0) if a.cv else w @ j
            previous = (None, None) if (epoch - 1) % (len(g) + 1) == 0 else self.memory[i]
            d = conjugate(g, *previous)
            self.memory[i] = (g, d)
            for m in range(21):
                x = np.clip(a.solution + self.beta**m * d, self.problem.lb, self.problem.ub)
                slope = g @ (x - a.solution)
                if slope >= 0:
                    continue
                trial = self.make_agent(x)
                change = trial.cv - a.cv if a.cv else (trial.costs - a.costs) @ w
                if trial.cv <= a.cv and change <= self.sigma * slope:
                    self.pop.agents[i] = trial
                    if bool(trial.cv) != bool(a.cv):
                        self.memory[i] = (None, None)
                    break
