"""Introduce complex constraints according to observed feasibility rates."""

from collections import deque

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize


class MSCMO(CooperativeOptimizer):
    """Progress from unconstrained search through violation minimization to feasibility."""

    def __init__(self, epoch, pop_size, *, window=100, threshold=0.01, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(window, int) or window < 1 or threshold < 0:
            raise ValueError("Invalid convergence window or threshold")
        self.window, self.threshold = window, threshold

    def post_initialization_hook(self):
        self.means = deque(maxlen=self.window + 1)
        self.count = 0
        self.priority = np.array([], int)
        self.strict = self.pop.get_constraints().shape[1] == 0
        self.feasible = []
        self.scores = SPEA2.fitness(self.pop.get_costs())[0]

    def select(self, pool):
        pop = Population(pool)
        g = pop.get_constraints()[:, self.priority[: self.count]]
        violation = np.maximum(0, g).sum(1)
        if self.strict:
            return strength_selection(pool, self.pop_size, violation)
        valid = [a for a, v in zip(pool, violation) if v == 0]
        if self.count:
            valid += [a for a in self.feasible if np.all(a.violations[self.priority[: self.count]] <= 0)]
            if valid:
                front = front_indices(Population(valid).get_costs(), 1)[0]
                self.feasible = strength_selection([valid[i] for i in front], self.pop_size)[0].agents
            else:
                self.feasible = []
        return strength_selection(pool, self.pop_size, values=np.column_stack((pop.get_costs(), violation)))

    def advance(self):
        self.means.clear()
        if self.count == 0:
            self.rate = (self.pop.get_constraints() <= 0).mean(0)
            self.priority = self.rate.argsort(kind="stable")
            self.count = 1
            self.pop = self.problem.generate_population(self.pop_size)
            self.nfe_counter += self.pop_size
        elif self.count < len(self.priority):
            self.count = len(self.priority) if self.rate[self.priority[self.count]] == 1 else self.count + 1
        else:
            self.strict = True
            pool = self.feasible + self.pop.agents
            f = Population(pool).get_costs()
            labels = angles(f - f.min(0), simplex_design(f.shape[1], self.pop_size)).argmin(1)
            keep = list(range(len(self.feasible)))
            rest = list(range(len(keep), len(pool)))
            while len(keep) < self.pop_size:
                counts = np.bincount(labels[keep], minlength=self.pop_size)
                keep.append(rest.pop(counts[labels[rest]].argmin()))
            self.pop = Population([pool[i] for i in keep])
        self.pop, self.scores = self.select(self.pop.agents)

    def evolve(self, epoch):
        if not self.strict:
            self.means.append(normalize(self.pop.get_costs()).mean(0))
            if (
                len(self.means) > self.window
                and np.max(np.abs(self.means[0] - self.means[-1])) <= self.threshold
            ):
                self.advance()
        new = self.breed(self.pop, self.scores, self.pop_size)
        self.pop, self.scores = self.select(self.pop.agents + new)
