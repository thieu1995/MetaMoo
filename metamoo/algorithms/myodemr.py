"""Many-objective differential evolution with mutation restriction (Denysiuk et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize


def restrict(v, width, rng):
    u = rng.random(v.shape)
    change = np.sign(u - 0.5) * (1 - (2 * np.minimum(u, 1 - u)) ** (1 / 21))
    noise = np.where(rng.random(v.shape) < 1 / v.shape[1], change * width, 0)
    return np.clip(v + noise, -width / 2, width / 2)


class MyODEMR(Optimizer):
    """Match each target to its closest remaining splitting-front candidate."""

    def __init__(self, epoch, pop_size, *, targets=500, cr=0.15, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(targets, int) or targets < 1 or not 0 <= cr <= 1:
            raise ValueError("Use positive targets and cr in [0,1]")
        self.epoch, self.pop_size, self.targets, self.cr = epoch, pop_size, targets, cr

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.targets)

    def trials(self):
        x = self.pop.get_solutions()
        i, j = self.generator.integers(len(x), size=(2, len(x)))
        step = restrict(x[i] - x[j], self.problem.ub - self.problem.lb, self.generator)
        y = x + np.where(self.generator.random(x.shape) < self.cr, step, 0)
        return self.make_agents(y)

    def evolve(self, epoch):
        pool = self.pop.agents + self.trials()
        fronts = rank_agents(pool, self.pop_size)
        keep = [pool[i] for row in fronts[:-1] for i in row]
        last = [pool[i] for i in fronts[-1]]
        f = normalize(Population(last).get_costs())
        targets = self.weights + min(0, f.sum(1).min() - 1)
        d = cdist(targets, f)
        for k in np.resize(self.generator.permutation(self.targets), self.pop_size - len(keep)):
            index = d[k].argmin()
            keep.append(last[index])
            d[:, index] = np.inf
        self.pop = Population(keep)
