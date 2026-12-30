"""Tighten an auxiliary violation limit while solving the main task."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population


def reduce_boundary(start, progress):
    if progress >= 1 or start <= 0:
        return 0.0
    power = max(0.01, (np.log(start) + 6) / np.log(2))
    return start * (1 - progress) ** power


def auxiliary(pool, n, bound):
    f, cv = Population(pool).get_costs(), Population(pool).get_cv()
    inside = cv <= bound
    chosen = []
    scores = []
    for mask in (inside, ~inside):
        if not mask.any() or len(chosen) == n:
            continue
        agents = [pool[i] for i in np.flatnonzero(mask)]
        values = np.column_stack((f[mask], cv[mask])) if mask is inside else f[mask]
        pop, fit = strength_selection(
            agents, min(len(agents), n - len(chosen)), None if mask is inside else cv[mask], values
        )
        chosen.extend(pop.agents)
        scores.extend(fit + (max(scores) + 1 if scores else 0))
    return Population(chosen), np.array(scores)


class MTCMO(CCMO):
    """Cooperate with a dynamically constrained auxiliary task."""

    def post_initialization_hook(self):
        self.start = self.pop.get_cv().max() or 1.0
        super().post_initialization_hook()
        self.helper_scores = SPEA2.fitness(self.helper.get_costs(), self.helper.get_cv())[0]

    def offspring_tasks(self):
        n = self.pop_size
        return self.breed(self.pop, self.primary_scores, (n + 1) // 2), self.breed(
            self.helper, self.helper_scores, n // 2
        )

    def evolve(self, epoch):
        self.boundary = reduce_boundary(self.start, (epoch - 1) / (self.epoch + 2))
        a, b = self.offspring_tasks()
        pool = self.pop.agents + a + b
        self.pop, self.primary_scores = strength_selection(pool, self.pop_size, Population(pool).get_cv())
        self.helper, self.helper_scores = auxiliary(self.helper.agents + b + a, self.pop_size, self.boundary)
