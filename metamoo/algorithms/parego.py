"""ParEGO for continuous expensive objectives."""

import numpy as np

from metamoo.algorithms._surrogate import SurrogateOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.kriging import Kriging, expected_improvement
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize


class ParEGO(SurrogateOptimizer):
    """One expensive observation per random scalarization."""

    def __init__(self, epoch, pop_size, *, rho=0.05, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= rho < np.inf:
            raise ValueError("rho must be finite and nonnegative")
        self.rho = rho

    @property
    def initial_size(self):
        return self.initial or 11 * len(self.problem.lb) - 1

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)

    def training_set(self, values):
        cap = self.initial_size + 25
        order = values.argsort(kind="stable")
        if len(order) <= cap:
            return order
        k = cap // 2
        return np.r_[order[:k], self.generator.choice(order[k:], cap - k, replace=False)]

    def evolve(self, epoch):
        self.weight = self.weights[self.generator.integers(self.pop_size)]
        scaled = normalize(self.pop.get_costs()) * self.weight
        target = scaled.max(axis=1) + self.rho * scaled.sum(axis=1)
        keep = self.training_set(target)
        x = self.pop.get_solutions()[keep]
        model = Kriging().fit(x, target[keep])

        def acquisition(trials):
            mean, std = model.predict(trials, True)
            return expected_improvement(mean[:, 0], std[:, 0], target.min())

        self.evaluate_infill(self.maximize(acquisition, x))
        self.pop = Population(list(self.evaluated))
