"""Alternative evolution and degeneration (Zou et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection, tournaments
from metamoo.algorithms.ccmo import CCMO
from metamoo.core.prototype import Agent, Population
from metamoo.utils.pareto import front_indices


class CAEAD(CCMO):
    """A constrained search with alternating helper relaxation."""

    def __init__(self, epoch, pop_size, *, variation="de", decay=0.05, threshold=0.01, **kwargs):
        super().__init__(epoch, pop_size, variation=variation, **kwargs)
        if not 0 < decay <= 1 or not 0 <= threshold < np.inf:
            raise ValueError("Use decay in (0,1] and a finite nonnegative threshold")
        self.decay, self.threshold = decay, threshold

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.epsilon = np.inf
        self.peak = 0
        self.tightening = False
        self.previous = None

    def transfer(self, n):
        a, b = tournaments(self.generator, self.helper_scores, 2 * n).reshape(2, -1)
        if self.variation == "ga":
            main = tournaments(self.generator, self.primary_scores, n)
            return [self.offspring([self.pop.agents[i], self.helper.agents[j]]) for i, j in zip(main, a)]
        y = self.helper.get_solutions()
        x = self.pop.get_solutions()
        trial = x + self.scale * (y[a] - y[b])
        trial = np.where(self.generator.random(x.shape) < self.cr, trial, x)
        return self.make_agents([self.mutator.do(Agent(row)).solution for row in trial])

    def evolve(self, epoch):
        f = self.helper.get_costs()
        total = f.sum()
        stable = self.previous is not None and abs(total - self.previous) <= self.threshold
        self.previous = total
        if not self.tightening and stable and len(front_indices(f, 1)[0]) == len(f):
            self.tightening = True
            self.epsilon = self.helper.get_cv().max()
            self.peak = max(self.peak, self.epsilon)
        n = self.pop_size if self.variation == "de" else self.pop_size // 2
        main = self.breed(self.pop, self.primary_scores, n)
        aux = self.breed(self.helper, self.helper_scores, n)
        if self.tightening:
            main += self.transfer(n)
            if self.epsilon > 1e-4:
                self.epsilon *= 1 - self.decay
            else:
                self.epsilon = self.peak
                self.tightening = False
        pool = self.pop.agents + main + aux
        self.pop, self.primary_scores = strength_selection(pool, self.pop_size, [a.cv for a in pool])
        pool = self.helper.agents + aux
        cv = Population(pool).get_cv()
        self.helper, self.helper_scores = strength_selection(
            pool, self.pop_size, np.where(cv <= self.epsilon, 0, cv)
        )
