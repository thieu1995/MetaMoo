"""Evaluation accounting and model-only variation for continuous optimization."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.core.repairer import BoundRepair
from metamoo.utils.kriging import latin_design


def unseen(x, previous):
    """Keep distinct trials whose decision vectors have not been evaluated."""
    known = set(map(tuple, np.round(previous, 12)))
    keep = []
    for i, key in enumerate(map(tuple, np.round(x, 12))):
        if key not in known:
            keep.append(i)
            known.add(key)
    return np.asarray(keep, int)


class SurrogateOptimizer(GeneticOptimizer):
    """Each epoch ends with one batch of real evaluations."""

    def __init__(self, epoch, pop_size, *, initial=None, inner=20, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if initial is not None and (not isinstance(initial, int) or initial < 2):
            raise ValueError("initial must be an integer >= 2")
        if not isinstance(inner, int) or inner < 1:
            raise ValueError("inner must be positive")
        self.initial = initial
        self.inner = inner

    @property
    def initial_size(self):
        return self.initial or self.pop_size

    def sample(self, n):
        return latin_design(n, self.problem.lb, self.problem.ub, self.generator)

    def initialization(self):
        if self._default_repair:
            self.repairer = BoundRepair(self.problem.lb, self.problem.ub)
        self.pop = Population(self.make_agents(self.sample(self.initial_size)))
        self.evaluated = list(self.pop.agents)
        self.update_archive(self.evaluated)

    def vary(self, x, n):
        i, j = self.generator.integers(len(x), size=(2, n))
        return self.mutator.batch(self.crossover.batch(x[i], x[j]))

    def evaluate_infill(self, points):
        new = self.make_agents(points)
        self.evaluated.extend(new)
        self.update_archive(new)
        return new

    def maximize(self, acquisition, starts=None):
        """Batch genetic search over a scalar acquisition function, excluding known sites."""
        n = self.pop_size
        known = np.array([a.solution for a in self.evaluated])
        x = self.sample(n)
        if starts is not None:
            k = min(n // 2, len(starts))
            x[:k] = self.mutator.batch(starts[:k])
        scores = acquisition(x)
        for _ in range(self.inner):
            children = self.vary(x, n)
            if n >= 4:
                children[-1] = self.sample(1)[0]
            combined = np.vstack((x, children))
            quality = np.r_[scores, acquisition(children)]
            active = unseen(combined, known)
            if len(active) == 0:
                return self.sample(1)
            keep = active[np.argsort(-quality[active], kind="stable")[:n]]
            x, scores = combined[keep], quality[keep]
        return x[:1]
