"""Type I robust NSGA-II with bounded sampling."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.crossover import SBXCrossover
from metamoo.core.prototype import Population
from metamoo.utils.kriging import latin_design
from metamoo.utils.pareto import rank_agents


class NSGA2DTI(NSGA2):
    def __init__(self, *args, samples=20, radius=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(samples, int) or samples < 1:
            raise ValueError("samples must be a positive integer")
        self.samples, self.radius = samples, np.asarray(radius, float)
        if not np.isfinite(self.radius).all() or (self.radius < 0).any():
            raise ValueError("radius must be finite and nonnegative")

    def effective(self, agents):
        lb, ub = self.problem.lb, self.problem.ub
        width = np.broadcast_to(self.radius, lb.shape) * (ub - lb)
        result = []
        for a in agents:
            lo = np.maximum(lb, a.solution - width)
            hi = np.minimum(ub, a.solution + width)
            group = Population(self.make_agents(latin_design(self.samples, lo, hi, self.generator)))
            robust = a.copy()
            robust.objectives = group.get_objectives().mean(axis=0)
            if a.violations is not None:
                robust.violations = group.get_constraints().mean(axis=0)
                robust.feasible = robust.cv == 0
            result.append(robust)
        return result

    def post_initialization_hook(self):
        super().post_initialization_hook()
        if self._auto_variation and isinstance(self.crossover, SBXCrossover):
            self.crossover.crossover_rate = 1.0
            self.crossover.eta = 10
            self.mutator.eta = 50
        self.nominal = self.pop
        self.pop = Population(self.effective(self.nominal.agents))

    def evolve(self, epoch):
        children = self.children(*self.mating())
        pool = self.pop.agents + self.effective(children)
        original = dict(zip(pool, self.nominal.agents + children))
        chosen = self.survivors(pool, rank_agents(pool, self.pop_size))
        self.pop = Population(chosen)
        self.nominal = Population([original[a] for a in chosen])
